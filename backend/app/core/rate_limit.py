"""滑动窗口限流（① 网关，防刷与控成本）。

为什么在网关而不是图里：限流是纯计数，与业务无关，进图只会多一次状态快照。
为什么用滑动窗口而不是固定窗口：固定窗口在窗口边界会出现 2 倍突发
（59s 打满 + 61s 再打满），医疗场景下这是无法接受的资源冲击。

实现是**单进程内存版**，接口保持 `check() / acquire()`：
多 worker 部署时替换成 Redis（INCR + EXPIRE 或 ZSET）即可，调用方不用改。
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from functools import lru_cache

from app.core.config import Settings, get_settings
from app.core.errors import RateLimitedError

# 超过该 key 数量时触发一次全量清理，防止大量一次性 IP 把内存撑大
_EVICT_THRESHOLD = 10_000


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    remaining: int
    retry_after: float  # 秒；allowed=True 时为 0


class SlidingWindowLimiter:
    """按 key 维护一个时间戳队列，只保留窗口内的请求。"""

    def __init__(self, max_requests: int, window_seconds: float) -> None:
        if max_requests <= 0 or window_seconds <= 0:
            raise ValueError("限流参数必须为正数")
        self._max = max_requests
        self._window = float(window_seconds)
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "SlidingWindowLimiter":
        s = settings or get_settings()
        return cls(s.rate_limit_requests, s.rate_limit_window_s)

    def _purge(self, key: str, now: float) -> deque[float]:
        """丢弃窗口外的旧记录；队头一定是最早的请求。"""
        bucket = self._hits.setdefault(key, deque())
        edge = now - self._window
        while bucket and bucket[0] <= edge:
            bucket.popleft()
        return bucket

    def _evict_idle(self, now: float) -> None:
        """key 数量过多时清理完全过期的桶，避免内存无界增长。"""
        if len(self._hits) < _EVICT_THRESHOLD:
            return
        edge = now - self._window
        for key in [k for k, q in self._hits.items() if not q or q[-1] <= edge]:
            self._hits.pop(key, None)

    def check(self, key: str, *, now: float | None = None) -> RateLimitResult:
        """只查询并记账，不抛异常。用于需要自定义响应头的场景。"""
        current = time.monotonic() if now is None else now
        with self._lock:
            self._evict_idle(current)
            bucket = self._purge(key, current)
            if len(bucket) >= self._max:
                # 需等到「最早一次请求」滑出窗口
                retry_after = max(bucket[0] + self._window - current, 0.0)
                return RateLimitResult(False, 0, round(retry_after, 3))
            bucket.append(current)
            return RateLimitResult(True, self._max - len(bucket), 0.0)

    def acquire(self, key: str) -> RateLimitResult:
        """超限直接抛 429，异常里带 retry_after，由全局处理器写 Retry-After 头。"""
        result = self.check(key)
        if not result.allowed:
            raise RateLimitedError(
                f"请求过于频繁，请 {result.retry_after:.0f} 秒后重试",
                detail={"retry_after": result.retry_after},
            )
        return result

    def reset(self, key: str | None = None) -> None:
        """测试与运维用：清空指定 key 或全部计数。"""
        with self._lock:
            if key is None:
                self._hits.clear()
            else:
                self._hits.pop(key, None)

    @property
    def active_keys(self) -> int:
        with self._lock:
            return len(self._hits)


@lru_cache(maxsize=1)
def get_limiter() -> SlidingWindowLimiter:
    return SlidingWindowLimiter.from_settings()


__all__ = ["RateLimitResult", "SlidingWindowLimiter", "get_limiter"]
