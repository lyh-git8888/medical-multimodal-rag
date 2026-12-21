"""图执行入口：API 层只调这里，不直接碰 LangGraph。

封装四件事：
1. **checkpointer**：默认落 SQLite（`data/state.sqlite3`），文件不可用时退回内存，
   并把这一降级记进日志——不因为持久化不可用就整单失败；
2. **启动 / 恢复**：`run()` 建初始 State 开跑，`resume()` 用 `Command(resume=...)` 继续；
3. **幂等**：恢复前先看 `snapshot.next`，已跑完的线程直接返回结果，不重复推进；
4. **异常归一**：R1/R2/R3 一律转成 `RunResult(status="error")`，由 API 层决定 HTTP 码，
   节点内部不再散落 try/except。
"""

from __future__ import annotations

import enum
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.agent.graph import build_graph, default_run_config
from app.agent.state import initial_state
from app.core.errors import AppError
from app.core.logging import get_logger, new_trace_id

try:  # 可选依赖：SQLite 持久化
    import aiosqlite
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
except ImportError:  # pragma: no cover - 环境缺包时走内存
    AsyncSqliteSaver = None  # type: ignore[assignment]

# checkpoint 里会落领域枚举（枚举实例随 model_dump 一起存），
# 必须显式登记，否则读取时会告警并可能在新版 langgraph 被直接拒绝。
_ALLOWED_MSGPACK_MODULES: list[tuple[str, ...]] = [
    ("app.core.schemas", name)
    for name in ("Flag", "RefRangeSource", "Section", "ExitKind", "Severity",
                 "Intent", "DocType", "InputForm")
] + [
    ("app.core.security", "Role"),
    ("app.core.security", "Capability"),
    ("app.core.errors", "ReasonCode"),
]

log = get_logger("app.agent.runtime")

# 对外可见的 State 字段：内部原始抽取结果不直接返回，避免泄漏未脱敏内容
_VISIBLE_KEYS = (
    "trace_id", "intent", "doc_type", "task_type",
    "fields", "dx", "meds", "missing",
    "critical_verified", "critical_confirmed",
    "evidence", "claims", "report",
    "verification", "confidence", "exit", "need_human", "human_reason",
    "degraded", "node_visits",
)


def _jsonable(value: Any) -> Any:
    """把 Enum / dataclass 之类的状态值转成可 JSON 序列化的形式。"""
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


@dataclass
class RunResult:
    """一次执行（或恢复）后的结果。status 决定 API 怎么回。"""

    trace_id: str
    status: Literal["done", "interrupted", "error"]
    state: dict[str, Any] = field(default_factory=dict)
    interrupt: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None

    @property
    def exit_kind(self) -> str | None:
        exit_info = self.state.get("exit") or {}
        return exit_info.get("kind") if isinstance(exit_info, dict) else None

    @property
    def report(self) -> str | None:
        return self.state.get("report")


class GraphRuntime:
    """进程内单例：编译一次图，跨请求复用。"""

    def __init__(self) -> None:
        self._graph: Any = None
        self._stack: AsyncExitStack | None = None
        self._conn: Any = None
        self._saver_kind: str = "none"

    @property
    def ready(self) -> bool:
        return self._graph is not None

    async def startup(self) -> None:
        if self._graph is not None:
            return

        saver: BaseCheckpointSaver | None = None
        stack = AsyncExitStack()
        await stack.__aenter__()

        if AsyncSqliteSaver is not None:
            try:
                from app.core.config import get_settings

                db_path = Path(get_settings().state_db_path)
                db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = await aiosqlite.connect(str(db_path))
                saver = AsyncSqliteSaver(
                    conn,
                    serde=JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_MSGPACK_MODULES),
                )
                # aiosqlite 连接已在 connect() 时启动线程，不能再进 AsyncExitStack，
                # 由 shutdown() 负责关闭
                self._conn = conn
                self._saver_kind = "sqlite"
            except Exception as exc:  # 落盘失败不该阻断服务
                log.warning("runtime.sqlite_unavailable", extra={"error": str(exc)})
                saver = None

        if saver is None:
            saver = MemorySaver()
            self._saver_kind = "memory"

        self._stack = stack
        self._graph = build_graph(saver)
        log.info("runtime.started", extra={"checkpointer": self._saver_kind})

    async def shutdown(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None
        if self._stack is not None:
            await self._stack.aclose()
        self._graph = None
        self._stack = None

    # ------------------------------------------------------------------ 执行
    def _graph_or_raise(self) -> Any:
        if self._graph is None:
            raise RuntimeError("GraphRuntime 尚未 startup()")
        return self._graph

    @staticmethod
    def _slim(state: dict[str, Any] | None) -> dict[str, Any]:
        source = state or {}
        return {k: _jsonable(source[k]) for k in _VISIBLE_KEYS if k in source}

    @staticmethod
    def _interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
        raw = result.get("__interrupt__")
        if not raw:
            return None
        first = raw[0] if isinstance(raw, (list, tuple)) else raw
        return _jsonable(getattr(first, "value", first))

    async def run(
        self,
        question: str,
        image_refs: list[str] | None = None,
        role_level: str = "patient",
        trace_id: str | None = None,
        extra_state: dict[str, Any] | None = None,
    ) -> RunResult:
        """从 START 跑一次完整解读，遇到 interrupt 就返回挂起。"""
        graph = self._graph_or_raise()
        tid = trace_id or new_trace_id()
        state = initial_state(
            trace_id=tid,
            question=question,
            image_refs=image_refs or [],
            role_level=role_level,
        )
        if extra_state:
            state.update(extra_state)

        try:
            result = await graph.ainvoke(state, default_run_config(tid))
        except AppError as exc:
            log.info("runtime.run_failed", extra={"code": exc.code, "layer": exc.layer.value})
            return RunResult(tid, "error", error_code=getattr(exc.code, "value", str(exc.code)), error_message=exc.message)
        except Exception as exc:  # 兜底：任何未被归一化的异常都要变成可读结果
            log.warning("runtime.run_crashed", extra={"error": str(exc), "type": type(exc).__name__})
            return RunResult(tid, "error", error_code="internal_error", error_message=str(exc))

        payload = self._interrupt_payload(result)
        return RunResult(
            trace_id=tid,
            status="interrupted" if payload else "done",
            state=self._slim(result),
            interrupt=payload,
        )

    async def resume(
        self,
        trace_id: str,
        action: str = "approve",
        note: str = "",
        reviewer: str = "",
    ) -> RunResult:
        """人工审核后恢复。已完成的线程直接返回现状，不重复执行。"""
        graph = self._graph_or_raise()
        cfg = default_run_config(trace_id)

        snapshot = await graph.aget_state(cfg)
        if not snapshot.next:  # 没有待执行节点 = 已经结束
            log.info("runtime.resume_noop", extra={"trace_id": trace_id})
            return RunResult(trace_id, "done", state=self._slim(snapshot.values))

        try:
            result = await graph.ainvoke(
                Command(resume={"action": action, "note": note, "reviewer": reviewer}), cfg
            )
        except AppError as exc:
            return RunResult(trace_id, "error", error_code=getattr(exc.code, "value", str(exc.code)), error_message=exc.message)
        except Exception as exc:
            log.warning("runtime.resume_crashed", extra={"error": str(exc)})
            return RunResult(trace_id, "error", error_code="internal_error", error_message=str(exc))

        payload = self._interrupt_payload(result)
        return RunResult(
            trace_id=trace_id,
            status="interrupted" if payload else "done",
            state=self._slim(result),
            interrupt=payload,
        )

    async def snapshot(self, trace_id: str) -> dict[str, Any]:
        """查线程当前状态：用于断线重连后恢复页面。"""
        graph = self._graph_or_raise()
        snap = await graph.aget_state(default_run_config(trace_id))
        return {
            "trace_id": trace_id,
            "pending": list(snap.next or []),
            "state": self._slim(snap.values),
        }

    async def list_pending(self, limit: int = 50) -> list[dict[str, Any]]:
        """待审核队列：从 checkpoint 里筛出 `next` 非空的线程。

        为什么要扫 checkpoint 而不是另建一张队列表：审核任务是图执行到一半的**状态**，
        另建表就多一份可能与图不一致的真相。SQLite 量级下（活跃线程数百）扫描成本可接受；
        真上量再换成按 `thread_id + status` 建索引的旁表。
        """
        graph = self._graph_or_raise()
        saver = graph.checkpointer
        if saver is None:
            return []

        # 先收集最近的线程；多取几倍，过滤掉已跑完的
        seen: dict[str, Any] = {}
        async for item in saver.alist(None, limit=limit * 4):  # type: ignore[union-attr]
            config = getattr(item, "config", None) or {}
            thread_id = (config.get("configurable") or {}).get("thread_id")
            if thread_id and thread_id not in seen:
                seen[thread_id] = {
                    "config": config,
                    "created_at": (getattr(item, "metadata", None) or {}).get("created_at", ""),
                }

        items: list[dict[str, Any]] = []
        for thread_id, meta in seen.items():
            snap = await graph.aget_state(meta["config"])
            if not snap.next:
                continue
            values = snap.values or {}
            items.append(
                {
                    "trace_id": thread_id,
                    "pending": list(snap.next),
                    "reason": self._reason_of(values),
                    "severity": self._severity_of(values),
                    "doc_type": str(values.get("doc_type") or "unknown"),
                    "question": str(values.get("question") or "")[:120],
                    "critical": {
                        "verified": bool(values.get("critical_verified")),
                        "confirmed": bool(values.get("critical_confirmed")),
                    },
                    "claims": len(values.get("claims") or []),
                    "created_at": meta["created_at"],
                }
            )

        # 危急值优先，其次最久未处理的先审（FIFO 避免饿死）
        items.sort(key=lambda item: (item["severity"] != "high", item["created_at"]))
        return items[:limit]

    @staticmethod
    def _reason_of(values: dict[str, Any]) -> str:
        """原因码优先取 human_reason，其次出口结论里的 reason。

        早期线程（或 R3 直转）只有 exit.reason，没有 human_reason；
        审核队列不能出现"原因空白"的条目——审核员不知道该看什么。
        """
        reason = str(values.get("human_reason") or "")
        if reason:
            return reason
        exit_decision = values.get("exit")
        if isinstance(exit_decision, dict):
            raw = exit_decision.get("reason")
            return getattr(raw, "value", raw) or "manual_review"
        raw = getattr(exit_decision, "reason", None)
        return getattr(raw, "value", None) or "manual_review"

    @staticmethod
    def _severity_of(values: dict[str, Any]) -> str:
        exit_decision = values.get("exit")
        if isinstance(exit_decision, dict):
            raw = exit_decision.get("severity")
            return getattr(raw, "value", raw) or "mid"
        raw = getattr(exit_decision, "severity", None)
        return getattr(raw, "value", None) or "mid"

    async def stream(
        self,
        question: str,
        image_refs: list[str] | None = None,
        role_level: str = "patient",
        trace_id: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """逐节点推送进度（SSE 用）。最后一个事件的 event 为 `done`。"""
        graph = self._graph_or_raise()
        tid = trace_id or new_trace_id()
        state = initial_state(
            trace_id=tid,
            question=question,
            image_refs=image_refs or [],
            role_level=role_level,
        )
        cfg = default_run_config(tid)

        yield {"event": "start", "trace_id": tid}
        try:
            async for chunk in graph.astream(state, cfg, stream_mode="updates"):
                for node, update in chunk.items():
                    yield {
                        "event": "node",
                        "trace_id": tid,
                        "node": node,
                        "keys": sorted((update or {}).keys()) if isinstance(update, dict) else [],
                    }
                    payload = self._interrupt_payload(update if isinstance(update, dict) else {})
                    if payload:
                        yield {"event": "interrupted", "trace_id": tid, "payload": payload}
        except AppError as exc:
            yield {"event": "error", "trace_id": tid, "code": getattr(exc.code, "value", str(exc.code)), "message": exc.message}
            return
        except Exception as exc:
            yield {"event": "error", "trace_id": tid, "code": "internal_error", "message": str(exc)}
            return

        snap = await graph.aget_state(cfg)
        yield {"event": "done", "trace_id": tid, "state": self._slim(snap.values)}


_runtime = GraphRuntime()


def get_runtime() -> GraphRuntime:
    return _runtime
