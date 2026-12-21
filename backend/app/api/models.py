"""HTTP 契约：请求与响应模型。

约定：
- **请求**只收最小必要字段，其余（角色、trace_id）由网关注入；
- **响应**永远带 `trace_id`，前端凭它查审计与断线重连；
- 状态字段直接复用 `core/schemas.py` 的领域模型，避免 API 层再造一套并行结构。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.schemas import (
    Claim,
    Confidence,
    DegradedRecord,
    Evidence,
    ExitDecision,
    LabItem,
    Verification,
)


class AnalyzeRequest(BaseModel):
    """一次解读请求。`question` 与 `image_refs` 至少要有一个。"""

    model_config = ConfigDict(extra="forbid")

    question: str = Field("", max_length=2000, description="自然语言提问")
    image_refs: list[str] = Field(default_factory=list, max_length=9, description="已上传图片的引用")
    critical_confirmed: bool = Field(False, description="人工已确认危急值（仅复核接口使用）")

    @model_validator(mode="after")
    def _need_input(self) -> AnalyzeRequest:
        if not self.question.strip() and not self.image_refs:
            raise ValueError("question 与 image_refs 至少提供一个")
        return self


class AnalyzeResponse(BaseModel):
    """解读结果。`status=interrupted` 时看 `interrupt` 字段。"""

    trace_id: str
    status: Literal["done", "interrupted"]
    exit: ExitDecision | None = None
    report: str | None = None
    fields: list[LabItem] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    confidence: Confidence | None = None
    verification: Verification | None = None
    degraded: list[DegradedRecord] = Field(default_factory=list)
    interrupt: dict[str, Any] | None = None
    node_visits: list[str] = Field(default_factory=list)


class ReviewRequest(BaseModel):
    """人工审核结论。"""

    model_config = ConfigDict(extra="forbid")

    action: Literal["approve", "reject"] = Field(..., description="approve=确认出报告，reject=驳回")
    note: str = Field("", max_length=1000, description="审核意见，会写进报告脚注")
    reviewer: str = Field("", max_length=64, description="审核人标识（工号或姓名）")


class ReviewResponse(BaseModel):
    trace_id: str
    status: Literal["done", "interrupted"]
    exit: ExitDecision | None = None
    report: str | None = None
    interrupt: dict[str, Any] | None = None


class TraceResponse(BaseModel):
    """断线重连：查线程当前状态与待执行节点。"""

    trace_id: str
    pending: list[str] = Field(default_factory=list)
    state: dict[str, Any] = Field(default_factory=dict)


class PendingReview(BaseModel):
    """审核队列的一条。字段刻意只留审核员决策所需，不塞完整 State。"""

    trace_id: str
    pending: list[str] = Field(default_factory=list)
    reason: str = ""
    severity: str = "mid"
    doc_type: str = "unknown"
    question: str = ""
    critical: dict[str, bool] = Field(default_factory=dict)
    claims: int = 0
    created_at: str = ""


class ReviewListResponse(BaseModel):
    total: int
    items: list[PendingReview] = Field(default_factory=list)


class MetaResponse(BaseModel):
    """前端启动时拉一次：预算、阈值、离线模式、支持的单据类型。"""

    version: str
    offline_mode: bool
    budget: dict[str, int]
    confidence_thresholds: dict[str, float]
    confidence_weights: dict[str, float]
    doc_types: list[str]
    reasons: list[str]


__all__ = [
    "AnalyzeRequest",
    "AnalyzeResponse",
    "ReviewRequest",
    "ReviewResponse",
    "TraceResponse",
    "MetaResponse",
]
