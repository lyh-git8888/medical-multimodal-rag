"""审核辅助小接口：证据详情 + 配置预览。

都只读、不改状态，用 snapshot() 拿到当前 checkpoint 里的 state。
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from app.api.deps import RuntimeDep, require
from app.core.config import get_settings
from app.core.logging import get_logger
from app.core.security import Capability

router = APIRouter(prefix="/analysis", tags=["诊断"])
log = get_logger("app.api.analysis_aux")


@router.get(
    "/{trace_id}/evidence",
    summary="查看一条诊断用了哪些证据（审核辅助）",
    dependencies=[Depends(require(Capability.REVIEW_APPROVE))],
)
async def get_trace_evidence(trace_id: str, runtime: RuntimeDep) -> dict[str, Any]:
    """拉当前 trace 的 evidence + citation_map + verification。

    审核员需要看到：
    1. 用了哪几条证据（chunk_id / source_file / section / snippet）；
    2. 每条 claim 引用了哪几条（citation_map 编号 → chunk_id）；
    3. verify 判定哪些 claim unsupported（verification）。

    普通 `GET /{trace_id}` 返回的 state 里已经有 evidence，但 citation_map 与 verification
    可能因为瘦身策略被裁剪过。这里从 checkpoint 直接取，只给审核员用，无权限的人看不到。
    """
    snap = await runtime.snapshot(trace_id)
    state = snap.get("state") or {}
    return {
        "trace_id": trace_id,
        "evidence": state.get("evidence") or [],
        "citation_map": state.get("citation_map") or {},
        "verification": state.get("verification") or {},
        "claims": state.get("claims") or [],
        "index_version": (state.get("evidence") or [{}])[0].get("index_version") if state.get("evidence") else None,
    }


@router.get(
    "/{trace_id}/report",
    summary="查看一条诊断的报告文本",
)
async def get_trace_report(trace_id: str, runtime: RuntimeDep) -> dict[str, Any]:
    snap = await runtime.snapshot(trace_id)
    state = snap.get("state") or {}
    return {
        "trace_id": trace_id,
        "status": state.get("status") or snap.get("pending") and "interrupted" or "done",
        "report": state.get("report"),
        "claims": state.get("claims") or [],
        "exit": state.get("exit"),
        "confidence": state.get("confidence"),
    }


@router.get("/meta/config", summary="只读预览当前生效配置（脱敏）")
async def preview_config() -> dict[str, Any]:
    """脱敏后的配置快照——给运维排查用，**永远不打印 API Key**。"""
    sensitive = ("api_key", "password", "secret")
    raw = get_settings().model_dump()

    def _redact(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _redact("***" if any(s in str(k).lower() for s in sensitive) else v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_redact(x) for x in obj]
        if isinstance(obj, str) and any(s in str(obj).lower() for s in sensitive):
            return "***"
        return obj

    return _redact(raw)


__all__ = ["router"]
