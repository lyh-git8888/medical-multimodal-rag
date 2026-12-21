"""⑤ 检索节点：把「异常指标 + 用户提问」变成带页码的可用证据。

链路（文档 01 §2 的 ⑤）：
    多路改写 → 元数据过滤 → 双路召回（向量 + BM25）→ RRF 融合 → 精排 → citation_map 升版

四个关键点：
1. **改写不是自由发挥**：query 由 IR 的异常项、诊断、用药、缺口推导，危急值前置提权；
2. **双路召回 + RRF**：向量管语义、BM25 管术语精确匹配（ICD / 药品通用名靠它）；
3. **精排失败可降级**：rerank 超时用融合分数继续并记 `degraded`，不阻断（R2）；
4. **空结果分三种**：
   - 首轮为空且没抽出任何字段（纯文本问答）→ R3，请求本身无米下锅；
   - 首轮为空但单据已抽出字段 → 转人工（`evidence_empty`），
     这不是"请求无法处理"，而是"库里有缺"，让医生看原单比给用户报错有用；
   - 补检索轮空不抛，交给 ⑧ 的出口路由判断——否则一次补检索不中就把整单打成人工。

召回、融合、精排的实现都在 `app/indexing/`，本节点只负责「要查什么」与「查完怎么记」。
"""

from __future__ import annotations

from typing import Any

from app.agent.budget import BudgetKind, spend
from app.agent.state import AgentState
from app.core.config import get_settings
from app.core.errors import RetrievalEmptyError
from app.core.logging import get_logger
from app.core.schemas import CitationMap
from app.indexing.retriever import get_retriever

log = get_logger("app.agent.nodes.retrieve")


def build_queries(state: dict[str, Any]) -> list[str]:
    """多路改写：每路一个检索意图，不是同一句话换个说法。

    顺序即提权：危急值相关查询排在最前，RRF 时天然占优。
    """
    queries: list[str] = []
    fields = state.get("fields") or []
    ir = state.get("ir") or {}

    critical = [f for f in fields if f.get("flag") == "critical"]
    abnormal = [f for f in fields if f.get("flag") in ("low", "high")]

    for item in critical:
        std = item.get("std") or item.get("name")
        queries.append(f"{std} 危急值 处理")
    for item in abnormal:
        std = item.get("std") or item.get("name")
        queries.append(f"{std} 偏低 临床意义" if item.get("flag") == "low" else f"{std} 偏高 临床意义")

    for dx in ir.get("dx") or []:
        queries.append(f"{dx.get('name')} 诊断标准")

    for med in ir.get("meds") or []:
        queries.append(f"{med.get('name')} 用法 禁忌")

    # ⑥/⑧ 回灌时带着具体缺口，检索才有目标
    for hyp in state.get("hypotheses") or []:
        queries.extend(hyp.get("missing_evidence") or [])

    question = (state.get("question") or "").strip()
    if question:
        queries.append(question)

    # 去空、去重、保序
    seen: set[str] = set()
    out: list[str] = []
    for query in queries:
        key = query.strip()
        if key and key not in seen:
            seen.add(key)
            out.append(key)
    return out[:6]  # 最多 6 路，超过对召回收益递减而成本线性上升


def _has_extracted(state: dict[str, Any]) -> bool:
    """是否已经从图上读出过字段。只有「读到了东西但查不到依据」才值得转人工。"""
    return bool(state.get("fields") or (state.get("raw_extract") or {}).get("items"))


async def retrieve_node(state: AgentState) -> dict[str, Any]:
    settings = get_settings()
    is_first_round = not (state.get("evidence") or [])

    ok, new_budget = spend(state, BudgetKind.RETRIEVE)
    if not ok:
        # 预算耗尽不算异常：带着已有证据继续，出口会按比例决定拒答还是人工
        log.info("retrieve.budget_exhausted")
        return {"budget": new_budget, "missing": ["budget:retrieve_exhausted"], "node_visits": ["retrieve"]}

    queries = build_queries(state)
    if not queries:
        if is_first_round:
            raise RetrievalEmptyError("没有可检索的内容")
        return {"budget": new_budget, "node_visits": ["retrieve"]}

    retriever = get_retriever()
    result = await retriever.search(
        queries,
        top_k=settings.retrieve_top_k,
        top_n=settings.rerank_top_n,
        min_score=settings.min_evidence_score,
    )
    evidence = result.evidence

    if not evidence:
        if is_first_round:
            if _has_extracted(state):
                # 单据读出来了，只是库里没有对应资料：转人工，不把用户顶回 422
                log.warning("retrieve.empty_with_extract", extra={"queries": len(queries)})
                return {
                    "budget": new_budget,
                    "evidence": [],
                    "need_human": True,
                    "human_reason": "evidence_empty",
                    "missing": ["retrieve:empty"],
                    "node_visits": ["retrieve"],
                }
            raise RetrievalEmptyError("检索结果为空", detail={"queries": len(queries)})
        log.info("retrieve.empty_on_refill")
        return {"budget": new_budget, "missing": ["retrieve:empty"], "node_visits": ["retrieve"]}

    # 证据集变化即升版：旧报告里的引用编号不能指向新证据
    previous = state.get("citation_map") or {"version": 1, "mapping": {}}
    citation_map = CitationMap(
        version=int(previous.get("version", 1)) + 1,
        mapping=dict(previous.get("mapping") or {}),
    )
    citation_map.add([item.chunk_id for item in evidence])

    updates: dict[str, Any] = {
        "evidence": [item.model_dump() for item in evidence],
        "citation_map": citation_map.model_dump(),
        "budget": new_budget,
        # 精排降级等 R2 记录随证据一起返回，报告脚注要写明
        "degraded": list(result.degraded),
        "node_visits": ["retrieve"],
    }
    log.info(
        "retrieve.done",
        extra={
            "queries": len(queries),
            "evidence": len(evidence),
            "version": result.version,
            "degraded": len(result.degraded),
        },
    )
    return updates


__all__ = ["build_queries", "retrieve_node"]
