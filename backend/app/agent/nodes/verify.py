"""⑧ 溯源校验 + 出口路由节点。

双轨实现：
- **规则 fallback**（`_check_claim`）：chunk_id 有效性 + 2-gram 文本重叠，无 LLM 依赖，测试可复现；
- **LLM 优先**（`_llm_verify_claims`）：把 claims × evidence 结构化喂给模型拿回 per_claim + support_ratio，语义判定更准。

什么时候走 LLM：`get_settings().llm_provider != "stub"`。任何失败都降级到规则。

校验做三件事：
1. **逐 claim 核对引用**：编号 / chunk / 文本关联，任一不满足即 unsupported；
2. **区分缺口与表述**：missing_evidence 指向「根本没有证据」（回 ⑤），unsupported_claims 指向「有证据但话说得不对」（打回 ⑦）；
3. **三因子置信度**：extract × support × verify，加权后与阈值比较。

出口判定**复用 `routers.router_exit`**，保证节点里写的出口与图实际走的边是同一份逻辑。
"""

from __future__ import annotations

from typing import Any

from app.agent.routers import router_exit
from app.agent.state import AgentState
from app.core.config import get_settings
from app.core.errors import AppError, DegradableError, RetryableError
from app.core.logging import get_logger
from app.core.schemas import (
    Confidence,
    ExitDecision,
    ExitKind,
    PerClaimCheck,
    Severity,
    Verification,
)

log = get_logger("app.agent.nodes.verify")

_MIN_OVERLAP = 2


# --------------------------------------------------------------------------
# 规则 fallback
# --------------------------------------------------------------------------
def _overlap_terms(text: str, snippet: str) -> int:
    grams = {text[i:i + 2] for i in range(max(len(text) - 1, 0))}
    if not grams:
        return 0
    return sum(1 for g in grams if g in snippet)


def _check_claim(
    claim: dict[str, Any],
    mapping: dict[str, str],
    evidence_by_id: dict[str, dict[str, Any]],
) -> PerClaimCheck:
    claim_id = claim.get("claim_id") or "unknown"
    cites = claim.get("cites") or []

    if not cites:
        return PerClaimCheck(claim_id=claim_id, supported=False, reason="no_citation")

    reverse = {no: cid for no, cid in mapping.items()}
    chunk_ids: list[str] = []
    for no in cites:
        chunk_id = reverse.get(str(no))
        if not chunk_id:
            return PerClaimCheck(claim_id=claim_id, supported=False, reason="broken_citation")
        if chunk_id not in evidence_by_id:
            return PerClaimCheck(claim_id=claim_id, supported=False, reason="missing_chunk")
        chunk_ids.append(chunk_id)

    text = claim.get("text") or ""
    best = max(
        (_overlap_terms(text, evidence_by_id[cid].get("snippet") or "") for cid in chunk_ids),
        default=0,
    )
    if best < _MIN_OVERLAP:
        return PerClaimCheck(claim_id=claim_id, supported=False, reason="weak_support")

    return PerClaimCheck(claim_id=claim_id, supported=True)


# --------------------------------------------------------------------------
# LLM 分支
# --------------------------------------------------------------------------
async def _llm_verify_claims(
    claims: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
) -> tuple[list[PerClaimCheck], float]:
    """调 LLM 做语义校验。抛异常让调用方捕获降级到规则。"""
    from app.llm.client import get_llm
    from app.llm.prompts import build_verify_messages

    llm = get_llm()
    messages = build_verify_messages(claims, evidence)
    result = await llm.chat(messages, response_json=True, max_tokens=1536)
    if not result.json:
        raise DegradableError("LLM verify 无法解析 JSON", detail={"snippet": result.text[:120]})

    raw_list = result.json.get("per_claim")
    if not isinstance(raw_list, list):
        raise DegradableError("LLM verify 输出 per_claim 不是数组")

    per_claim: list[PerClaimCheck] = []
    for raw in raw_list:
        if not isinstance(raw, dict):
            continue
        claim_id = str(raw.get("claim_id") or "")
        if not claim_id:
            continue
        supported = bool(raw.get("supported", False))
        per_claim.append(PerClaimCheck(claim_id=claim_id, supported=supported))

    raw_ratio = result.json.get("support_ratio")
    support_ratio = float(raw_ratio) if isinstance(raw_ratio, (int, float)) else 0.0
    return per_claim, support_ratio


def _apply_llm_per_claim(
    llm_per_claim: list[PerClaimCheck],
    rule_per_claim: list[PerClaimCheck],
) -> list[PerClaimCheck]:
    """把 LLM 结果覆盖规则结果。claim_id 为锚点，规则结果作为 fallback 填充。"""
    llm_index = {p.claim_id: p for p in llm_per_claim}
    merged: list[PerClaimCheck] = []
    for rule_check in rule_per_claim:
        merged.append(llm_index.get(rule_check.claim_id, rule_check))
    # LLM 可能返回规则里没有的 claim（不该发生，但容错处理）
    known_ids = {c.claim_id for c in merged}
    for llm_check in llm_per_claim:
        if llm_check.claim_id not in known_ids:
            merged.append(llm_check)
    return merged


# --------------------------------------------------------------------------
# 辅助
# --------------------------------------------------------------------------
def _contraindication_hits(state: dict[str, Any]) -> list[str]:
    meds = (state.get("ir") or {}).get("meds") or []
    if not meds:
        return []
    names = [m.get("name") for m in meds if m.get("name")]
    hits: list[str] = []
    for ev in state.get("evidence") or []:
        section = ev.get("section") or ""
        if "相互作用" in section or "禁忌" in section:
            hits.append(f"{'/'.join(names)} × {ev.get('source_file')}#{ev.get('chunk_id')}")
    return hits


def _severity(kind: ExitKind, critical: bool) -> Severity:
    """三档优先级：危急值 > 转人工 > 其他（避免队列里危急值被普通转人工盖住）。"""
    if critical:
        return Severity.HIGH
    return Severity.MID if kind is ExitKind.HUMAN_REVIEW else Severity.LOW


# --------------------------------------------------------------------------
# 节点
# --------------------------------------------------------------------------
async def verify_node(state: AgentState) -> dict[str, Any]:
    """返回增量：verification / confidence / exit / need_human / human_reason / degraded（可能）。"""
    settings = get_settings()

    mapping = (state.get("citation_map") or {}).get("mapping") or {}
    evidence_by_id = {
        ev.get("chunk_id"): ev
        for ev in (state.get("evidence") or [])
        if ev.get("chunk_id")
    }
    evidence_all = state.get("evidence") or []
    claims = state.get("claims") or []

    # 规则先跑（做结构性校验：引用存在否）——这部分 LLM 也替代不了
    rule_per_claim = [_check_claim(claim, mapping, evidence_by_id) for claim in claims]

    # LLM 做语义判定（"文本和证据真的有关吗"）
    degraded_record: dict[str, Any] | None = None
    per_claim: list[PerClaimCheck] = rule_per_claim
    use_llm = settings.llm_provider != "stub" and bool(claims)

    if use_llm:
        try:
            llm_per_claim, _ = await _llm_verify_claims(claims, evidence_all)
            per_claim = _apply_llm_per_claim(llm_per_claim, rule_per_claim)
        except (RetryableError, DegradableError, AppError) as exc:
            log.warning("verify.llm_failed", extra={"exc_type": type(exc).__name__})
            degraded_record = {
                "node": "verify",
                "code": "llm_failed",
                "layer": "R2",
                "detail": {"exc_type": type(exc).__name__},
            }
            # per_claim 已经是 rule_per_claim，什么都不用改

    unsupported = [c.claim_id for c in per_claim if not c.supported]

    # 缺口来自推理阶段明确声明的 missing_evidence，不用猜
    gaps: list[str] = []
    for hyp in state.get("hypotheses") or []:
        for gap in hyp.get("missing_evidence") or []:
            if gap not in gaps:
                gaps.append(gap)

    verification = Verification(
        per_claim=per_claim,
        unsupported_claims=unsupported,
        missing_evidence=gaps,
        contraindication_hits=_contraindication_hits(state),
    )

    # 三因子置信度
    visited = state.get("node_visits") or []
    extract_conf = (
        float((state.get("extract_confidence") or {}).get("overall", 0.0))
        if "doc" in visited
        else None
    )
    verify_rate = (
        sum(1 for c in per_claim if c.supported) / len(per_claim)
        if per_claim
        else 0.0
    )
    confidence = Confidence(
        extract=round(extract_conf, 4) if extract_conf is not None else None,
        support=round(verification.support_ratio, 4),
        verify=round(verify_rate, 4),
    )
    confidence.total = confidence.weighted(settings.confidence_weights)

    updates: dict[str, Any] = {
        "verification": verification.model_dump(),
        "confidence": confidence.model_dump(),
    }

    # 出口判定必须复用 router_exit
    probe = {**state, **updates}
    kind_key = router_exit(probe)
    kind = {
        "reject": ExitKind.REJECT,
        "human_review": ExitKind.HUMAN_REVIEW,
        "done": ExitKind.REPORT,
    }[kind_key]

    if kind is ExitKind.REJECT:
        reason = "no_evidence"
    elif kind is ExitKind.HUMAN_REVIEW and state.get("critical_verified") and not state.get("critical_confirmed"):
        reason = "critical_unconfirmed"
    elif kind is ExitKind.HUMAN_REVIEW and state.get("human_reason") == "evidence_empty":
        reason = "evidence_empty"
    elif kind is ExitKind.HUMAN_REVIEW and extract_conf is not None and extract_conf < settings.conf_mid:
        reason = "extract_low_confidence"
    elif kind is ExitKind.HUMAN_REVIEW and unsupported:
        reason = "low_confidence_with_unsupported"
    elif kind is ExitKind.HUMAN_REVIEW:
        reason = "low_confidence"
    else:
        reason = "verified"

    decision = ExitDecision(
        kind=kind,
        reason=reason,
        need_human=kind is ExitKind.HUMAN_REVIEW,
        severity=_severity(kind, bool(state.get("critical_verified"))),
    )

    updates["exit"] = decision.model_dump()
    updates["node_visits"] = ["verify"]
    updates["need_human"] = decision.need_human
    if decision.need_human:
        updates["human_reason"] = reason
    if degraded_record:
        updates["degraded"] = [degraded_record]

    log.info(
        "verify.done",
        extra={
            "claims": len(claims),
            "unsupported": len(unsupported),
            "gaps": len(gaps),
            "support_ratio": round(verification.support_ratio, 3),
            "total_conf": confidence.total,
            "via": "llm" if use_llm and not degraded_record else "rule",
            "exit": kind.value,
            "reason": reason,
        },
    )
    return updates


__all__ = ["verify_node"]
