"""四个条件路由：把 LLM 的自由跳转收窄成有限枚举。

每个 router 只返回**字符串 key**，真正的目标节点由 `XXX_MAP` 穷举声明；
LangGraph 拿到未在 mapping 中的 key 会直接报错，不会静默走错边。

设计约束（文档 03 §M4）：
- 判定顺序即优先级：`router_verify` 先判「缺口能不能补」，再判「表述能不能改」；
- 预算是硬闸：余量为 0 时不进入回退环，直接走向出口；
- 危急值单独一条：`critical_verified and not critical_confirmed` 一律人工。

router 全部是纯函数，便于单测——给定 state 就能断言下一跳，不用跑整张图。
"""

from __future__ import annotations

from typing import Any, Literal

from app.agent.budget import BudgetKind, remaining
from app.core.config import get_settings


# --------------------------------------------------------------------------
# 节点名常量：避免字符串在 nodes / graph / routers 三处各写一遍
# --------------------------------------------------------------------------
class Node:
    TRIAGE = "triage"                # ② 路由分诊
    DOC = "doc"                      # ③ 图文理解
    IR = "ir"                        # ④ IR 归一
    RETRIEVE = "retrieve"            # ⑤ 检索
    REASON = "reason"                # ⑥ 推理
    REPORT = "report"                # ⑦ 报告
    VERIFY = "verify"                # ⑧ 校验
    HUMAN_REVIEW = "human_review"    # ⑩ 人工
    REJECT = "reject"                # 拒答
    END = "__end__"


def _attr(container: Any, name: str, default: Any) -> Any:
    """兼容 Pydantic 对象与 dict 两种形态（State 里两者都可能出现）。"""
    if container is None:
        return default
    if isinstance(container, dict):
        return container.get(name, default)
    return getattr(container, name, default)


# --------------------------------------------------------------------------
# ② 之后：知识问答旁路 / 正常抽取
# --------------------------------------------------------------------------
def router_triage(state: dict[str, Any]) -> Literal["retrieve", "extract"]:
    """无图可抽（知识问答 / 纯文本用药咨询）直接进 ⑤；有图才进 ③。"""
    if state.get("intent") == "knowledge_qa" or not (state.get("image_refs") or []):
        return "retrieve"
    return "extract"


TRIAGE_MAP = {"retrieve": Node.RETRIEVE, "extract": Node.DOC}


# --------------------------------------------------------------------------
# ③ 之后：抽取自检不过 → 回 ② 重分诊一次
# --------------------------------------------------------------------------
def router_after_extract(state: dict[str, Any]) -> Literal["retriage", "ir"]:
    """命中率过低说明模板选错了（分诊问题），不是抽取能力问题。

    注意：图上画成 ② 的自环，实际触发点在 ③ 之后——命中率是 ③ 的产出。
    重分诊上限 1 次（budget.triage_retry），避免「分诊错 → 全 miss」无限循环。
    """
    settings = get_settings()
    hit_rate = float(state.get("extract_hit_rate", 1.0) or 0.0)
    if hit_rate < settings.extract_min_hit_rate and remaining(state, BudgetKind.TRIAGE) > 0:
        return "retriage"
    return "ir"


EXTRACT_MAP = {"retriage": Node.TRIAGE, "ir": Node.IR}


# --------------------------------------------------------------------------
# ⑥ 之后：还有缺口且预算够 → 回 ⑤ 补检索
# --------------------------------------------------------------------------
def router_reason(state: dict[str, Any]) -> Literal["retrieve", "report"]:
    """危急值走单轮（single_pass）：不补检索，但仍然过了推理，不是跳过推理。"""
    # 检索为空且已转人工：没有证据，推理无输入，直接出空报告交给 ⑧ 转人工，
    # 省一轮 LLM 预算（出口由 need_human 决定，不会因为跳过推理就发出结论）
    if state.get("need_human") and state.get("human_reason") == "evidence_empty":
        return "report"
    if state.get("reason_mode") == "single_pass":
        return "report"

    hypotheses = state.get("hypotheses") or []
    has_gap = any(_attr(h, "missing_evidence", []) for h in hypotheses)
    if has_gap and remaining(state, BudgetKind.RETRIEVE) > 0:
        return "retrieve"
    return "report"


REASON_MAP = {"retrieve": Node.RETRIEVE, "report": Node.REPORT}


# --------------------------------------------------------------------------
# ⑧ 之后：先补证据，再改表述，最后出口
# --------------------------------------------------------------------------
def router_verify(state: dict[str, Any]) -> Literal["retrieve", "rewrite", "exit"]:
    """顺序不能反：先判缺口能否被检索满足，再判是否只是表述问题。

    若把 rewrite 放在前面，会出现「证据里根本没有这条」却白烧两轮重写，
    最后仍然转人工。
    """
    verification = state.get("verification")
    unsupported = _attr(verification, "unsupported_claims", []) or []
    if not unsupported:
        return "exit"

    gaps = _attr(verification, "missing_evidence", []) or []
    if gaps:
        if remaining(state, BudgetKind.RETRIEVE) > 0:
            return "retrieve"
        # 缺口补不了就直接出口：重写只能改表述，变不出证据来
        return "exit"
    if remaining(state, BudgetKind.REWRITE) > 0:
        return "rewrite"
    return "exit"


VERIFY_MAP = {"retrieve": Node.RETRIEVE, "rewrite": Node.REPORT, "exit": Node.VERIFY}


# --------------------------------------------------------------------------
# ⑧ 末端：三路出口（原 ⑨ 置信度闸门并入此处）
# --------------------------------------------------------------------------
def router_exit(state: dict[str, Any]) -> Literal["reject", "human_review", "done"]:
    """三路互斥且穷举：拒答 / 人工 / 出报告。

    判定顺序有意如此：
    1. 完全没有依据 → 拒答（不给推断结论）；
    2. 危急值未人工确认 → 人工（医学上最危险的场景，优先级高于置信度）；
    3. 中低置信或节点主动要求 → 人工；
    4. 其余 → 出报告。
    """
    settings = get_settings()

    evidence = state.get("evidence") or []
    verification = state.get("verification")

    # support_ratio 是 Verification 的派生属性，model_dump() 后不会出现，
    # 因此这里要能从 per_claim 现算——否则出口会全部误判为「无依据」
    support_ratio = _attr(verification, "support_ratio", None)
    if support_ratio is None:
        per_claim = _attr(verification, "per_claim", []) or []
        support_ratio = (
            sum(1 for c in per_claim if _attr(c, "supported", False)) / len(per_claim)
            if per_claim else 0.0
        )
    support_ratio = float(support_ratio or 0.0)

    if not evidence or support_ratio == 0.0:
        # 单据已读出字段、只是库里没有对应资料：这不属于"可以拒答"，
        # 让医生看原单比回一句"暂无依据"有用得多
        if state.get("human_reason") == "evidence_empty":
            return "human_review"
        return "reject"

    if state.get("critical_verified") and not state.get("critical_confirmed"):
        return "human_review"

    # 抽取都不可信时，后面结论再"自洽"也不能出报告：
    # 加权总分会被 support/verify 拉高，这里用抽取质量单独设一道硬闸。
    # 只有真正走过 ③ 抽取的链路才适用这道闸：旁路 A 没有抽取环节，不该被它误判
    visited = state.get("node_visits") or []
    if "doc" in visited:
        extract_map = state.get("extract_confidence") or {}
        if float(_attr(extract_map, "overall", 0.0) or 0.0) < settings.conf_mid:
            return "human_review"

    confidence = state.get("confidence")
    total = _attr(confidence, "total", None)
    total = float(total) if total is not None else 0.0
    if total < settings.conf_high or state.get("need_human"):
        return "human_review"

    return "done"


EXIT_MAP = {"reject": Node.REJECT, "human_review": Node.HUMAN_REVIEW, "done": Node.END}


__all__ = [
    "Node",
    "router_triage", "router_after_extract", "router_reason", "router_verify", "router_exit",
    "TRIAGE_MAP", "EXTRACT_MAP", "REASON_MAP", "VERIFY_MAP", "EXIT_MAP",
]
