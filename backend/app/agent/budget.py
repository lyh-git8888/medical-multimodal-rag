"""共享预算：双循环共用一个钱包。

纪律（文档 03 §M5）：
1. 预算**只在这里扣减**，业务节点不算账；
2. 内层 ReAct 的每次补查也走这里，否则「外层节点级检索 + 内层工具级检索」会双层失控；
3. 扣到 0 是**正常出口**，不抛异常——抛异常会被某个 `except` 变成转人工，
   而正确的行为是带着 `missing_evidence` 进 ⑧ 由出口路由决定拒答还是转人工。

LangGraph 的节点不能原地改 state，因此这里的接口统一返回「增量 dict」，
节点用 `return {"budget": new_budget}` 写回。
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import Any

from app.core.config import get_settings
from app.core.schemas import Budget

log = logging.getLogger("app.agent.budget")


class BudgetKind(str, Enum):
    RETRIEVE = "retrieve"   # ⑤ 首轮批量检索 / ⑥ 内层单点补查 / ⑧ 缺口回灌
    REWRITE = "rewrite"     # ⑧ 打回 ⑦ 重写（仅表述问题）
    LLM = "llm"             # 任一 LLM / VLM 调用的兜底上限
    TRIAGE = "triage"       # ② 自环重分诊，上限 1


def read_budget(state: dict[str, Any]) -> Budget:
    """从 State 还原预算对象。

    脏数据（缺键、负数、非整数）不抛异常：记 warning 并夹到合法范围，
    原因是预算损坏不该让一次解读整体失败——多给一次机会比直接转人工更合理。
    """
    raw = state.get("budget") or {}
    defaults = get_settings().budget_defaults

    def pick(key: str) -> int:
        value = raw.get(key, defaults[key])
        try:
            value = int(value)
        except (TypeError, ValueError):
            log.warning("budget.invalid_value", extra={"key": key, "value": repr(value)})
            return defaults[key]
        if value < 0:
            log.warning("budget.negative_value", extra={"key": key, "value": value})
            return 0
        return value

    budget = Budget(
        retrieve_left=pick("retrieve_left"),
        rewrite_left=pick("rewrite_left"),
        llm_left=pick("llm_left"),
        triage_retry=min(pick("triage_retry"), 1),
    )
    return budget


def dump_budget(budget: Budget) -> dict[str, int]:
    """回写 State 用。只放四个计数，不放派生状态（State 必须可序列化）。"""
    return {
        "retrieve_left": budget.retrieve_left,
        "rewrite_left": budget.rewrite_left,
        "llm_left": budget.llm_left,
        "triage_retry": budget.triage_retry,
    }


def spend(state: dict[str, Any], kind: BudgetKind) -> tuple[bool, dict[str, int]]:
    """尝试扣一次预算。

    返回 `(是否扣成功, 新预算 dict)`。扣失败时预算不变且不抛异常，
    由调用方决定「走出口」还是「降级继续」。
    """
    budget = read_budget(state)
    if kind is BudgetKind.RETRIEVE:
        ok = budget.spend_retrieve()
    elif kind is BudgetKind.REWRITE:
        ok = budget.spend_rewrite()
    elif kind is BudgetKind.LLM:
        ok = budget.spend_llm()
    else:  # TRIAGE：上限 1，用累加而不是扣减
        if budget.triage_retry >= 1:
            ok = False
        else:
            budget.triage_retry += 1
            ok = True

    if not ok:
        log.info("budget.exhausted", extra={"kind": kind.value, **dump_budget(budget)})
    return ok, dump_budget(budget)


def remaining(state: dict[str, Any], kind: BudgetKind) -> int:
    budget = read_budget(state)
    return {
        BudgetKind.RETRIEVE: budget.retrieve_left,
        BudgetKind.REWRITE: budget.rewrite_left,
        BudgetKind.LLM: budget.llm_left,
        BudgetKind.TRIAGE: 1 - budget.triage_retry,
    }[kind]


def is_exhausted(state: dict[str, Any]) -> bool:
    """两个回退环都无剩余次数时，图必须走向出口。"""
    return read_budget(state).exhausted


def snapshot(state: dict[str, Any]) -> dict[str, int]:
    """日志用快照，避免把整个 state 打进日志。"""
    return dump_budget(read_budget(state))


__all__ = [
    "BudgetKind", "read_budget", "dump_budget", "spend",
    "remaining", "is_exhausted", "snapshot",
]
