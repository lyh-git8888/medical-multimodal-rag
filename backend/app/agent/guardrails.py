"""异常分层的执行器：所有对模型 / 检索 / OCR 的调用都套这一层。

三层行为（与 app/core/errors.py 的分类一一对应）：
- **R1 可重试**：指数退避 + 抖动，次数由 `LLM_MAX_RETRIES` 控制；重试不消耗业务预算；
- **R2 可降级**：**不重试**，把降级事实写进 `degraded[]` 后继续（用等价信息，不猜内容）；
- **R3 不可恢复**：立即抛出，由上层节点转人工。

为什么 R2 不重试：rerank 超时重试只会把延迟翻倍，而融合分数已经够用；
降级的价值在于「不断链」，不在于「再赌一次」。

为什么不做通用装饰器：节点需要拿到 `degraded[]` 增量去写 State，
装饰器会把这个返回值藏起来，反而更难读。所以这里只提供函数式封装。
"""

from __future__ import annotations

import asyncio
import random
import time
from typing import Any, Awaitable, Callable, TypeVar

from app.core.config import get_settings
from app.core.errors import (
    AppError,
    DegradableError,
    ErrorLayer,
    classify_exception,
    degraded_entry,
)
from app.core.logging import get_logger

T = TypeVar("T")

log = get_logger("app.agent.guardrails")

# 退避参数：2 的幂次增长，单次不超过 8s，避免把一次请求拖成分钟级
_BASE_DELAY_S = 0.5
_MAX_DELAY_S = 8.0


def _attempts() -> int:
    """总尝试次数 = 重试次数 + 1（配置里 LLM_MAX_RETRIES 表示重试次数）。"""
    return get_settings().llm_max_retries + 1


def _delay(attempt: int) -> float:
    """第 attempt 次失败后的等待时长（attempt 从 1 开始），带 full jitter 防惊群。"""
    raw = min(_BASE_DELAY_S * (2 ** (attempt - 1)), _MAX_DELAY_S)
    return random.uniform(0, raw)


def _should_retry(exc: BaseException) -> bool:
    return classify_exception(exc) is ErrorLayer.RETRYABLE


def retry(fn: Callable[[], T], *, node: str, attempts: int | None = None) -> T:
    """同步版：只对 R1 重试。R2/R3 立即抛出，交给调用方处理。"""
    total = attempts or _attempts()
    last_exc: BaseException | None = None

    for attempt in range(1, total + 1):
        try:
            return fn()
        except BaseException as exc:  # noqa: BLE001 —— 需要按分类决定是否继续
            if not _should_retry(exc):
                raise
            last_exc = exc
            if attempt == total:
                break
            wait = _delay(attempt)
            log.warning(
                "guardrail.retry",
                extra={"node": node, "attempt": attempt, "wait_s": round(wait, 2), "exc_type": type(exc).__name__},
            )
            time.sleep(wait)

    assert last_exc is not None
    log.error("guardrail.retry_exhausted", extra={"node": node, "attempts": total})
    raise last_exc


async def aretry(fn: Callable[[], Awaitable[T]], *, node: str, attempts: int | None = None) -> T:
    """异步版。图内节点是 async 的，模型调用统一走这里。"""
    total = attempts or _attempts()
    last_exc: BaseException | None = None

    for attempt in range(1, total + 1):
        try:
            return await fn()
        except BaseException as exc:  # noqa: BLE001
            if not _should_retry(exc):
                raise
            last_exc = exc
            if attempt == total:
                break
            wait = _delay(attempt)
            log.warning(
                "guardrail.retry",
                extra={"node": node, "attempt": attempt, "wait_s": round(wait, 2), "exc_type": type(exc).__name__},
            )
            await asyncio.sleep(wait)

    assert last_exc is not None
    log.error("guardrail.retry_exhausted", extra={"node": node, "attempts": total})
    raise last_exc


def degradation(exc: BaseException, *, node: str, fallback: T | None = None) -> tuple[T | None, dict[str, Any] | None]:
    """R2 降级封装。

    用法：
        value, degraded = degradation(exc, node="retrieve", fallback=fused_scores)
        if degraded: updates["degraded"] = [degraded]

    只有 R2 才会返回降级记录；R1 走到这里说明重试已用尽、R3 则本来就是致命错误，
    两者都原样抛出，避免把「拿不到证据」伪装成「降级继续」。
    """
    if isinstance(exc, DegradableError) or classify_exception(exc) is ErrorLayer.DEGRADABLE:
        record = degraded_entry(exc, node=node)
        log.warning("guardrail.degraded", extra={"node": node, "reason": record["code"]})
        return fallback, record
    raise exc


def is_fatal(exc: BaseException) -> bool:
    """出口路由用：判断这次失败是否必须交人工（R3）。"""
    return classify_exception(exc) is ErrorLayer.FATAL


def reason_of(exc: BaseException) -> str:
    """取原因码字符串，写进 `human_reason` 与出口 reason。"""
    if isinstance(exc, AppError):
        return exc.code.value
    return "internal_error"


__all__ = ["retry", "aretry", "degradation", "is_fatal", "reason_of"]
