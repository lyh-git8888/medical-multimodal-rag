"""整图装配：7 个节点 + 4 个 router + 3 路出口。

拓扑（与文档 03 §3 一致）：

    START → ②triage ─┬─(知识问答)→ ⑤retrieve
                     └─(解读/咨询)→ ③doc ─(命中率过低 ×1)→ ②triage
                                          ↓
                                        ④ir → ⑤retrieve → ⑥reason ─┬─(有缺口)→ ⑤
                                                                    └→ ⑦report
                                                                         ↓
                                                                    ⑧verify ─┬─(缺口)→ ⑤
                                                                             ├─(表述)→ ⑦
                                                                             └→ exit_gate
                                                                                  ├→ reject → END
                                                                                  ├→ human_review → END
                                                                                  └→ END

两个实现细节：
1. **⑤ → ⑥ 是普通边**：危急值不跳过推理，只把 ⑥ 的模式设为 `single_pass`；
2. **`exit_gate` 是零成本中转节点**：LangGraph 的条件边不能嵌套，
   而 `router_verify` 之后还要再判一次出口，因此用一个只记录不判断的节点承载第二次路由。
   出口结论本身由 ⑧ 用 `router_exit` 算好写进 `state.exit`，这里只读，不重算。
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agent.nodes.doc import doc_node
from app.agent.nodes.human import human_review_node, reject_node
from app.agent.nodes.ir import ir_node
from app.agent.nodes.reason import reason_node
from app.agent.nodes.report import report_node
from app.agent.nodes.retrieve import retrieve_node
from app.agent.nodes.triage import triage_node
from app.agent.nodes.verify import verify_node
from app.agent.routers import (
    router_after_extract,
    router_exit,
    router_reason,
    router_triage,
    router_verify,
)
from app.agent.state import AgentState
from app.core.config import get_settings
from app.core.logging import get_logger

log = get_logger("app.agent.graph")

# router_verify 的三个去处；"exit" 走中转节点再分流
VERIFY_ROUTES = {"retrieve": "retrieve", "rewrite": "report", "exit": "exit_gate"}
EXIT_ROUTES = {"reject": "reject", "human_review": "human_review", "done": END}


def _exit_route(state: dict[str, Any]) -> str:
    """出口分流：优先用 ⑧ 已算好的结论，缺失时回退到 router_exit 现算。"""
    exit_info = state.get("exit") or {}
    kind = exit_info.get("kind") if isinstance(exit_info, dict) else getattr(exit_info, "kind", None)
    value = getattr(kind, "value", kind)
    if value == "reject":
        return "reject"
    if value == "human_review":
        return "human_review"
    if value == "report":
        return "done"
    return router_exit(state)


async def exit_gate_node(_state: AgentState) -> dict[str, Any]:
    """只记录到达出口，不做判断——判断在 ⑧ 里已经做完。"""
    return {"node_visits": ["exit_gate"]}


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    """装配并编译整张图。传 checkpointer 才能用 interrupt / 断点续跑。"""
    graph = StateGraph(AgentState)

    graph.add_node("triage", triage_node)
    graph.add_node("doc", doc_node)
    graph.add_node("ir", ir_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("reason", reason_node)
    graph.add_node("report", report_node)
    graph.add_node("verify", verify_node)
    graph.add_node("exit_gate", exit_gate_node)
    graph.add_node("reject", reject_node)
    graph.add_node("human_review", human_review_node)

    graph.add_edge(START, "triage")
    graph.add_conditional_edges("triage", router_triage, {"retrieve": "retrieve", "extract": "doc"})
    graph.add_conditional_edges("doc", router_after_extract, {"retriage": "triage", "ir": "ir"})
    graph.add_edge("ir", "retrieve")
    graph.add_edge("retrieve", "reason")            # 危急值不跳过推理，只改 ⑥ 的模式
    graph.add_conditional_edges("reason", router_reason, {"retrieve": "retrieve", "report": "report"})
    graph.add_edge("report", "verify")
    graph.add_conditional_edges("verify", router_verify, VERIFY_ROUTES)
    graph.add_conditional_edges("exit_gate", _exit_route, EXIT_ROUTES)
    graph.add_edge("reject", END)
    graph.add_edge("human_review", END)

    compiled = graph.compile(checkpointer=checkpointer)
    log.info(
        "graph.compiled",
        extra={"nodes": len(graph.nodes), "checkpointer": type(checkpointer).__name__ if checkpointer else "none"},
    )
    return compiled


def default_run_config(trace_id: str) -> dict[str, Any]:
    """一次解读的标准运行配置：线程号 = trace_id，递归上限来自配置。"""
    settings = get_settings()
    return {
        "configurable": {"thread_id": trace_id},
        "recursion_limit": settings.recursion_limit,
    }


__all__ = ["build_graph", "default_run_config", "VERIFY_ROUTES", "EXIT_ROUTES"]
