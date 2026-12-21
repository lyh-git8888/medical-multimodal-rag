"""⑥ 推理与鉴别节点（ReAct）。

产出 `hypotheses[]`：每条都是「一个可被校验的结论 + 它依赖哪些证据」。

双轨实现：
- **规则 fallback**（`_infer_one`）：纯字符串匹配 + 模板拼装，无 LLM 依赖，测试可复现；
- **LLM 优先**（`_llm_infer`）：把异常指标 + 证据结构化喂给模型，拿回 hypotheses JSON。

什么时候走 LLM：`get_settings().llm_provider != "stub"` **且** 这是本轮第一次进入 ⑥（`reason_mode` 还没被设过）。
多轮补检索回来的第二次进入走规则——此时 hypotheses 是累积 reducer，LLM 再跑一次会重复计数。

**任何 LLM 失败都降级到规则**：
- RetryableError（R1）已被客户端自动重试 `llm_max_retries` 次后抛；
- DegradableError / 裸 AppError（R2）捕获，log.warning 后走规则；
- 降级时显式记录 `degraded: [{"node":"reason","code":"llm_failed","layer":"R2"}]`。

危急值走单轮（`reason_mode="single_pass"`）时不产出缺口，但**仍然推理**——跳过推理等于把误报责任留给模板。
"""

from __future__ import annotations

from typing import Any

from app.agent.budget import BudgetKind, spend
from app.agent.state import AgentState
from app.core.errors import AppError, DegradableError, RetryableError
from app.core.logging import get_logger
from app.core.schemas import Hypothesis

log = get_logger("app.agent.nodes.reason")

_FLAG_CN = {"low": "偏低", "high": "偏高", "critical": "危急值", "normal": "正常", "unknown": "未判定"}

# 规则 fallback 的结论句模板
_CONCLUSION_TEMPLATE = "{std}{flag_cn}（{value} {unit}，参考 {ref}）：{evidence_hint}"


# --------------------------------------------------------------------------
# 规则 fallback（不动，和 M4 之前一样）
# --------------------------------------------------------------------------
def _match_evidence(terms: list[str], evidence: list[dict[str, Any]]) -> list[str]:
    hit: list[str] = []
    for ev in evidence:
        snippet = ev.get("snippet") or ""
        if any(term and term in snippet for term in terms):
            hit.append(ev.get("chunk_id"))
    return [cid for cid in hit if cid]


def _rule_infer_one(item: dict[str, Any], evidence: list[dict[str, Any]], single_pass: bool) -> Hypothesis:
    std = item.get("std") or item.get("name") or "指标"
    flag = item.get("flag") or "unknown"
    ref = (item.get("ref_range") or {}).get("raw") or "未提供"
    value = item.get("value")
    unit = item.get("unit") or ""

    claim = f"{std}{_FLAG_CN.get(flag, flag)}"
    supports = _match_evidence([std, str(item.get("name") or "")], evidence)

    if supports:
        hint = "已检索到与该指标相关的指南/规范条目"
        missing: list[str] = []
        confidence = 0.82 if flag != "critical" else 0.9
    else:
        hint = "未检索到支撑该指标判断的证据"
        missing = [] if single_pass else [f"{std} 临床意义 指南"]
        confidence = 0.3

    conclusion = _CONCLUSION_TEMPLATE.format(
        std=std, flag_cn=_FLAG_CN.get(flag, flag),
        value=value, unit=unit, ref=ref, evidence_hint=hint,
    )
    return Hypothesis(
        claim=claim, conclusion=conclusion, confidence=confidence,
        support_evidence=supports, missing_evidence=missing,
    )


def _rule_infer_qa(question: str, evidence: list[dict[str, Any]], single_pass: bool) -> Hypothesis:
    supports = [ev.get("chunk_id") for ev in evidence[:3] if ev.get("chunk_id")]
    if supports:
        return Hypothesis(
            claim=question,
            conclusion="依据检索到的资料：" + "；".join((ev.get("snippet") or "")[:60] for ev in evidence[:2]),
            confidence=0.75, support_evidence=supports, missing_evidence=[],
        )
    return Hypothesis(
        claim=question, conclusion="现有资料不足以回答该问题",
        confidence=0.2, support_evidence=[],
        missing_evidence=[] if single_pass else [question],
    )


def _rule_infer(
    abnormal: list[dict[str, Any]],
    question: str,
    evidence: list[dict[str, Any]],
    single_pass: bool,
) -> list[Hypothesis]:
    out: list[Hypothesis] = []
    for item in abnormal:
        out.append(_rule_infer_one(item, evidence, single_pass))
    if not abnormal and question:
        out.append(_rule_infer_qa(question, evidence, single_pass))
    return out


# --------------------------------------------------------------------------
# LLM 分支
# --------------------------------------------------------------------------
async def _llm_infer(
    abnormal: list[dict[str, Any]],
    question: str,
    evidence: list[dict[str, Any]],
    single_pass: bool,
) -> list[Hypothesis]:
    """调 LLM 生成 hypotheses。失败抛 AppError（调用方统一捕获降级到规则）。"""
    from app.llm.client import get_llm
    from app.llm.prompts import build_reason_messages

    llm = get_llm()
    messages = build_reason_messages(abnormal, evidence, single_pass)
    result = await llm.chat(messages, response_json=True, max_tokens=1536)
    if not result.json:
        raise DegradableError("LLM 返回无法解析的 JSON", detail={"snippet": result.text[:120]})

    raw_list = result.json.get("hypotheses")
    if not isinstance(raw_list, list):
        raise DegradableError("LLM 输出 hypotheses 不是数组")

    out: list[Hypothesis] = []
    for raw in raw_list:
        if not isinstance(raw, dict):
            continue
        claim = str(raw.get("claim") or "").strip()
        if not claim:
            continue
        conclusion = str(raw.get("conclusion") or claim).strip()
        confidence = float(raw.get("confidence") or 0.5)
        supports = [str(x) for x in (raw.get("evidence_id") or [])]
        missing = [str(x) for x in (raw.get("missing_evidence") or [])]
        out.append(Hypothesis(
            claim=claim, conclusion=conclusion,
            confidence=max(0.0, min(1.0, confidence)),
            support_evidence=supports, missing_evidence=missing,
        ))
    return out


# --------------------------------------------------------------------------
# 节点
# --------------------------------------------------------------------------
async def reason_node(state: AgentState) -> dict[str, Any]:
    """返回增量：hypotheses / reason_mode / budget / degraded（可能）。"""
    from app.core.config import get_settings

    fields = state.get("fields") or []
    evidence = state.get("evidence") or []
    question = (state.get("question") or "").strip()

    critical = [f for f in fields if f.get("flag") == "critical"]
    single_pass = bool(critical) and bool(state.get("critical_verified"))
    mode = "single_pass" if single_pass else "multi_pass"

    ok, new_budget = spend(state, BudgetKind.LLM)
    if not ok:
        log.warning("reason.llm_budget_exhausted")
        return {"budget": new_budget, "reason_mode": mode, "node_visits": ["reason"]}

    existing = {h.get("claim") for h in (state.get("hypotheses") or [])}
    abnormal = [f for f in fields if f.get("flag") in ("low", "high", "critical")]

    use_llm = (
        get_settings().llm_provider != "stub"
        and not state.get("reason_mode")  # 首次进入才跑 LLM
    )

    hypotheses: list[Hypothesis] = []
    degraded_record: dict[str, Any] | None = None

    if use_llm:
        try:
            hypotheses = await _llm_infer(abnormal, question, evidence, single_pass)
        except (RetryableError, DegradableError, AppError) as exc:
            log.warning("reason.llm_failed", extra={"exc_type": type(exc).__name__, "snippet": str(exc)[:80]})
            degraded_record = {
                "node": "reason",
                "code": "llm_failed",
                "layer": "R2",
                "detail": {"exc_type": type(exc).__name__},
            }
            hypotheses = _rule_infer(abnormal, question, evidence, single_pass)
    else:
        hypotheses = _rule_infer(abnormal, question, evidence, single_pass)

    new_hypotheses = [h for h in hypotheses if h.claim not in existing]

    updates: dict[str, Any] = {
        "hypotheses": [h.model_dump() for h in new_hypotheses],
        "reason_mode": mode,
        "budget": new_budget,
        "node_visits": ["reason"],
    }
    if degraded_record:
        updates["degraded"] = [degraded_record]

    log.info(
        "reason.done",
        extra={
            "mode": mode,
            "via": "llm" if use_llm and not degraded_record else "rule",
            "new_hypotheses": len(new_hypotheses),
            "with_gap": sum(1 for h in new_hypotheses if h.missing_evidence),
            "supported": sum(1 for h in new_hypotheses if h.support_evidence),
        },
    )
    return updates


__all__ = ["reason_node"]
