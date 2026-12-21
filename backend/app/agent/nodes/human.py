"""出口节点：拒答（reject）与人工审核（human_review）。

两个节点都在图内，但只有 `human_review` 会**挂起**——用 LangGraph 的 `interrupt()`
把控制权交还给调用方，等专业人员处理完再 resume。

三条纪律：
1. **挂起前把材料备齐**：报告、证据链、校验结果、原因码一次性塞进 payload，
   人工打开工单就能判断，不用回查数据库；
2. **恢复必须幂等**：`interrupt()` 恢复时节点会从头重跑，因此节点内不做任何写操作，
   只根据 resume 值产出增量；
3. **危急值病例的人工确认是硬前置**：`approve` 只表示"人看过了"，
   不代表系统可以绕过校验——`critical_confirmed` 单独落字段，审计可查。
"""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from app.agent.state import AgentState
from app.core.logging import get_logger
from app.core.schemas import ExitDecision, ExitKind, Severity

log = get_logger("app.agent.nodes.human")

_REJECT_TEXT = (
    "现有资料不足以给出可靠解读：未检索到能支撑结论的证据，或证据与问题不匹配。\n\n"
    "建议：补充更清晰的单据照片，或携带原件线下就医/咨询药师。\n\n"
    "> 系统不对无证据的问题给出推断性结论。"
)


async def reject_node(state: AgentState) -> dict[str, Any]:
    """无依据 → 拒答。不改 exit（verify 已写好），只产出对外文案。"""
    log.info("exit.reject", extra={"missing": len(state.get("missing") or [])})
    return {
        "report": _REJECT_TEXT,
        "exit": ExitDecision(kind=ExitKind.REJECT, reason="no_evidence", need_human=False).model_dump(),
        "need_human": False,
        "node_visits": ["reject"],
    }


async def human_review_node(state: AgentState) -> dict[str, Any]:
    """挂起等人工。恢复后按 `action` 决定是出报告还是仍拒答。"""
    existing = state.get("exit") or {}
    reason = state.get("human_reason") or existing.get("reason") or "manual_review"
    severity = existing.get("severity") or Severity.MID.value

    payload = {
        "task": "review_report",
        "trace_id": state.get("trace_id"),
        "reason": reason,
        "severity": severity,
        "question": state.get("question"),
        "report": state.get("report"),
        "claims": state.get("claims") or [],
        "evidence": [
            {
                "chunk_id": e.get("chunk_id"),
                "source": f"{e.get('source_file')}#p{e.get('page')}",
                "section": e.get("section"),
            }
            for e in (state.get("evidence") or [])
        ],
        "critical": {
            "verified": bool(state.get("critical_verified")),
            "confirmed": bool(state.get("critical_confirmed")),
        },
        "confidence": state.get("confidence") or {},
        "verification": {
            "unsupported": (state.get("verification") or {}).get("unsupported_claims") or [],
            "missing": (state.get("verification") or {}).get("missing_evidence") or [],
        },
    }

    decision = interrupt(payload)
    decision = decision if isinstance(decision, dict) else {"action": str(decision)}
    action = decision.get("action", "reject")

    log.info("exit.human_resumed", extra={"action": action, "reason": reason})

    updates: dict[str, Any] = {"node_visits": ["human_review"]}

    if action == "approve":
        updates["exit"] = ExitDecision(
            kind=ExitKind.REPORT,
            reason=f"human_approved:{reason}",
            need_human=False,
            severity=Severity(severity) if severity in Severity._value2member_map_ else Severity.MID,
        ).model_dump()
        updates["critical_confirmed"] = True
        updates["need_human"] = False
        updates["human_reason"] = None
        if decision.get("note"):
            updates["report"] = (state.get("report") or "") + f"\n\n> 审核意见：{decision['note']}"
    else:
        updates["exit"] = ExitDecision(
            kind=ExitKind.REJECT,
            reason=f"human_rejected:{reason}",
            need_human=False,
            severity=Severity.MID,
        ).model_dump()
        updates["need_human"] = False
        updates["human_reason"] = None
        updates["report"] = _REJECT_TEXT

    return updates


__all__ = ["reject_node", "human_review_node"]
