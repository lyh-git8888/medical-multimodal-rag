"""统一异常体系：R1 可重试 / R2 可降级不猜测 / R3 不可恢复。

约定（与文档 03 §M6、docs/04 的 guardrails.py 对应）：
- **R1 可重试**：超时、限流、5xx、连接抖动 → 退避重试，不消耗业务预算，不进人工队列；
- **R2 可降级不猜测**：rerank 超时、单 OCR 分片失败、单路改写失败 → 用等价信息继续，写 degraded[]；
- **R3 不可恢复**：图片不可读、Schema 校验失败、检索为空、抽取全 miss → 转人工，带原因码。

刻意**不提供**「预算耗尽异常」：预算是正常出口，不是错误（见文档 03 §M5）。
所有异常都带 `code`（原因码），用于人工队列排序、指标统计与前端提示。
"""

from __future__ import annotations

import asyncio
from enum import Enum
from typing import Any


class ErrorLayer(str, Enum):
    """异常分层。值同时用于日志字段与 state.degraded[] 的分层标记。"""

    RETRYABLE = "R1"       # 可重试
    DEGRADABLE = "R2"      # 可降级不猜测
    FATAL = "R3"           # 不可恢复

    @property
    def label(self) -> str:
        return {
            ErrorLayer.RETRYABLE: "可重试",
            ErrorLayer.DEGRADABLE: "可降级不猜测",
            ErrorLayer.FATAL: "不可恢复",
        }[self]


class ReasonCode(str, Enum):
    """原因码：写入 state.human_reason / exit 原因，前后端共用同一套字符串。"""

    # ---- R1 ----
    LLM_TIMEOUT = "llm_timeout"
    LLM_RATE_LIMIT = "llm_rate_limit"
    LLM_UPSTREAM_5XX = "llm_upstream_5xx"
    NETWORK_ERROR = "network_error"
    RATE_LIMITED = "rate_limited"  # 本端限流（我方拒绝），与上游限流区分
    # ---- R2 ----
    RERANK_TIMEOUT = "rerank_timeout"
    OCR_SHARD_FAILED = "ocr_shard_failed"
    QUERY_REWRITE_FAILED = "query_rewrite_failed"
    EMBED_PARTIAL_FAILED = "embed_partial_failed"
    # ---- R3 ----
    IMAGE_UNREADABLE = "image_unreadable"
    SCHEMA_INVALID = "schema_invalid"
    RETRIEVAL_EMPTY = "retrieval_empty"
    EXTRACT_ALL_MISS = "extract_all_miss"
    AUTH_FAILED = "auth_failed"
    PERMISSION_DENIED = "permission_denied"
    QUALITY_REJECTED = "quality_rejected"
    VLM_UNAVAILABLE = "vlm_unavailable"
    # ---- 出口 ----
    NO_EVIDENCE = "no_evidence"                # 无依据 → 拒答
    LOW_CONFIDENCE = "low_confidence"          # 中低置信 → 人工
    CRITICAL_UNCONFIRMED = "critical_unconfirmed"  # 危急值未确认 → 强制人工
    INTERNAL = "internal_error"


class AppError(Exception):
    """所有业务异常的基类。

    子类只声明 `layer` / `code` / `status_code` 三件事，
    重试与降级行为由 layer 推导，避免调用方各处重复判断。
    """

    layer: ErrorLayer = ErrorLayer.FATAL
    code: ReasonCode = ReasonCode.INTERNAL
    status_code: int = 500

    def __init__(
        self,
        message: str,
        *,
        code: ReasonCode | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        # detail 只放字段名、页码、节点名这类元信息，禁止放原文与患者信息
        self.detail = detail or {}

    @property
    def retryable(self) -> bool:
        return self.layer is ErrorLayer.RETRYABLE

    @property
    def degradable(self) -> bool:
        return self.layer is ErrorLayer.DEGRADABLE

    def to_dict(self) -> dict[str, Any]:
        """给 API 与日志用的结构。不含堆栈，不含原始输入。"""
        return {
            "code": self.code.value,
            "layer": self.layer.value,
            "message": self.message,
            "detail": self.detail,
            "status_code": self.status_code,
        }

    def __str__(self) -> str:  # 日志里一眼能看出分层与原因码
        return f"[{self.layer.value}/{self.code.value}] {self.message}"


# --------------------------------------------------------------------------
# R1 可重试
# --------------------------------------------------------------------------
class RetryableError(AppError):
    layer = ErrorLayer.RETRYABLE
    status_code = 503


class LLMTimeoutError(RetryableError):
    code = ReasonCode.LLM_TIMEOUT


class LLMRateLimitError(RetryableError):
    code = ReasonCode.LLM_RATE_LIMIT


class LLMUpstreamError(RetryableError):
    code = ReasonCode.LLM_UPSTREAM_5XX


class NetworkError(RetryableError):
    code = ReasonCode.NETWORK_ERROR


class RateLimitedError(RetryableError):
    """我方网关限流（429）。客户端退避后重试，不计入人工队列。"""

    code = ReasonCode.RATE_LIMITED
    status_code = 429


# --------------------------------------------------------------------------
# R2 可降级不猜测
# --------------------------------------------------------------------------
class DegradableError(AppError):
    """降级只降「信息获取方式」，绝不降「有没有证据」这条底线。"""

    layer = ErrorLayer.DEGRADABLE
    status_code = 200


class RerankTimeoutError(DegradableError):
    code = ReasonCode.RERANK_TIMEOUT


class OCRShardFailedError(DegradableError):
    code = ReasonCode.OCR_SHARD_FAILED


class QueryRewriteFailedError(DegradableError):
    code = ReasonCode.QUERY_REWRITE_FAILED


class EmbedPartialFailedError(DegradableError):
    code = ReasonCode.EMBED_PARTIAL_FAILED


# --------------------------------------------------------------------------
# R3 不可恢复
# --------------------------------------------------------------------------
class FatalError(AppError):
    layer = ErrorLayer.FATAL
    status_code = 422


class ImageUnreadableError(FatalError):
    code = ReasonCode.IMAGE_UNREADABLE


class SchemaValidationError(FatalError):
    code = ReasonCode.SCHEMA_INVALID


class RetrievalEmptyError(FatalError):
    """检索为空 → 出口走拒答，而不是编一段话。"""

    code = ReasonCode.RETRIEVAL_EMPTY


class ExtractionMissError(FatalError):
    code = ReasonCode.EXTRACT_ALL_MISS


class AuthError(AppError):
    """网关外抛出，直接 401 返回，不进入图，因此不会触发转人工。"""

    code = ReasonCode.AUTH_FAILED
    status_code = 401


class PermissionDeniedError(AppError):
    """同上：角色 × 单据类型 × 字段的权限不足，在网关层拦掉。"""

    code = ReasonCode.PERMISSION_DENIED
    status_code = 403


class QualityRejectedError(FatalError):
    """图片质量不达标：前端提示重拍，不建图任务。"""

    code = ReasonCode.QUALITY_REJECTED
    status_code = 400


# --------------------------------------------------------------------------
# 分类与工具
# --------------------------------------------------------------------------
_RETRYABLE_STATUS = {408, 409, 425, 429}
_RETRYABLE_KEYWORDS = ("timeout", "ratelimit", "rate_limit", "connection", "temporarily")


def classify_exception(exc: BaseException) -> ErrorLayer:
    """把任意异常归到三层之一。

    优先看显式状态码（openai / httpx 的异常都带 status_code），
    再看异常类名兜底；拿不准一律按 R3 处理——宁可多转一次人工，也不放过一条无据结论。
    """
    if isinstance(exc, AppError):
        return exc.layer

    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return ErrorLayer.RETRYABLE

    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(status, int):
        if status in _RETRYABLE_STATUS or 500 <= status < 600:
            return ErrorLayer.RETRYABLE
        return ErrorLayer.FATAL

    name = type(exc).__name__.lower()
    if any(word in name for word in _RETRYABLE_KEYWORDS):
        return ErrorLayer.RETRYABLE

    return ErrorLayer.FATAL


def is_retryable(exc: BaseException) -> bool:
    return classify_exception(exc) is ErrorLayer.RETRYABLE


def to_reason_code(exc: BaseException) -> ReasonCode:
    """异常 → 原因码。落 state.human_reason 与指标统计时统一用这个。"""
    if isinstance(exc, AppError):
        return exc.code
    layer = classify_exception(exc)
    if layer is ErrorLayer.RETRYABLE:
        return ReasonCode.LLM_UPSTREAM_5XX
    return ReasonCode.INTERNAL


def degraded_entry(exc: BaseException, *, node: str) -> dict[str, Any]:
    """构造 state.degraded[] 的一条记录。

    只记节点、原因码与时间无关的元信息；
    不记异常原文（可能含患者数据），排查靠 trace_id + 节点名。
    """
    return {
        "node": node,
        "code": to_reason_code(exc).value,
        "layer": classify_exception(exc).value,
        "detail": getattr(exc, "detail", {}),
    }
