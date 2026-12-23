"""影像专家通道（③ 的可选并行输入）：默认关闭。

对外只暴露 `run_experts()`：③ 节点不该知道注册表、超时、异常分类这些细节，
就像它不该知道 VLM / OCR / 预处理一样（对照 `doc_understanding.understand()`）。

行为约定：
1. **配置未开启 → 立刻返回空结果**，一次外部调用都不发；
2. **开启但没有匹配的 Adapter → 返回空结果 + note**，不算降级：
   没配模型不是故障，不该污染 `degraded`（那条通道本来就是可选的）；
3. **单个 Adapter 失败 / 超时 → 该条 `status=failed` 并记 R2 降级**，其余照常调用；
4. **全程不重试**：超时即失败。影像模型动辄十几秒，重试会把主链路响应时间拖到不可控。

不变量：本函数永不抛异常。影像通道挂了，主链路必须还能出报告。
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from app.core.config import get_settings
from app.core.logging import get_logger
from app.expert_imaging import registry
from app.expert_imaging.contract import ExamRef, ExpertStatus, FindingReport

log = get_logger("app.expert_imaging")


@dataclass
class ExpertRunResult:
    """一次专家通道调用的汇总。`reports` 含失败条目，调用方据 status 区分。"""

    reports: list[FindingReport] = field(default_factory=list)
    degraded: list[dict[str, object]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    adapters: int = 0

    @property
    def ok_reports(self) -> list[FindingReport]:
        return [r for r in self.reports if r.status is not ExpertStatus.FAILED]


async def run_experts(exam_refs: list[dict[str, object]]) -> ExpertRunResult:
    """对每条检查引用调用匹配的专家模型。永不抛异常。"""
    settings = get_settings()

    if not settings.expert_imaging_enabled:
        return ExpertRunResult(notes=["expert_channel_disabled"])

    refs = [_to_exam_ref(item) for item in (exam_refs or [])]
    refs = [ref for ref in refs if ref is not None]
    if not refs:
        return ExpertRunResult(notes=["no_exam_ref"])

    reports: list[FindingReport] = []
    degraded: list[dict[str, object]] = []
    notes: list[str] = []
    adapters_hit = 0

    for ref in refs:
        adapters = registry.get_enabled(ref.modality, ref.body_part)
        if not adapters:
            notes.append(f"no_adapter:{ref.modality or 'unknown'}")
            continue
        adapters_hit += len(adapters)
        for adapter in adapters:
            report, record = await _call_one(adapter, ref, settings.expert_imaging_timeout_s)
            reports.append(report)
            if record is not None:
                degraded.append(record)

    log.info(
        "expert.done",
        extra={
            "refs": len(refs),
            "adapters": adapters_hit,
            "ok": sum(1 for r in reports if r.status is not ExpertStatus.FAILED),
            "failed": sum(1 for r in reports if r.status is ExpertStatus.FAILED),
            "notes": len(notes),
        },
    )
    return ExpertRunResult(reports=reports, degraded=degraded, notes=notes, adapters=adapters_hit)


async def _call_one(
    adapter: object,
    ref: ExamRef,
    timeout_s: int,
) -> tuple[FindingReport, dict[str, object] | None]:
    """调一个模型：成功返回报告，失败返回 status=failed 的报告 + 降级记录。"""
    name = getattr(adapter, "name", "unknown")
    version = getattr(adapter, "version", "")
    started = time.monotonic()

    try:
        report = await asyncio.wait_for(adapter.infer(ref), timeout=timeout_s)  # type: ignore[attr-defined]
    except asyncio.TimeoutError:
        return _failed(ref, name, version, started, "timeout"), _degraded(name, "timeout")
    except Exception as exc:  # noqa: BLE001 —— 第三方 Adapter 的任何异常都不许拖垮主链路
        log.warning("expert.adapter_failed", extra={"adapter": name, "exc_type": type(exc).__name__})
        return _failed(ref, name, version, started, type(exc).__name__), _degraded(name, type(exc).__name__)

    # 模型自报的 exam_ref 不可信，以调用方传入的为准（避免串单）
    if report.exam_ref != ref.ref:
        report = report.model_copy(update={"exam_ref": ref.ref})
    return report, None


def _failed(ref: ExamRef, name: str, version: str, started: float, error: str) -> FindingReport:
    return FindingReport(
        exam_ref=ref.ref,
        modality=ref.modality,
        body_part=ref.body_part,
        model_name=name or "unknown",
        model_version=version,
        findings=[],
        status=ExpertStatus.FAILED,
        latency_ms=int((time.monotonic() - started) * 1000),
        error=error[:200],
    )


def _degraded(name: str, error: str) -> dict[str, object]:
    return {
        "node": "doc",
        "code": "expert_failed",
        "layer": "R2",
        "detail": {"adapter": name, "error": error},
    }


def _to_exam_ref(item: object) -> ExamRef | None:
    """把 State 里的字典转成契约对象；缺 ref 的条目直接丢弃（不猜）。"""
    if not isinstance(item, dict):
        return None
    ref = str(item.get("ref") or "").strip()
    if not ref:
        return None
    return ExamRef(
        ref=ref,
        modality=str(item.get("modality") or "").strip(),
        body_part=str(item.get("body_part") or "").strip(),
    )


__all__ = ["ExpertRunResult", "run_experts"]
