"""解读相关接口：提交、查状态、人工审核、SSE 进度。

路由顺序有讲究：`/stream` 必须声明在 `/{trace_id}` 之前，
否则会被路径参数吞掉（FastAPI 按声明顺序匹配）。
"""

from __future__ import annotations

import json
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from sse_starlette.sse import EventSourceResponse

from app.agent.runtime import RunResult
from app.api.deps import CurrentUser, RuntimeDep, TraceIdDep, UserDep, rate_limit, require
from app.api.models import AnalyzeRequest, AnalyzeResponse, ReviewRequest, ReviewResponse, TraceResponse
from app.core.errors import (
    ExtractionMissError,
    FatalError,
    ImageUnreadableError,
    LLMTimeoutError,
    PermissionDeniedError,
    QualityRejectedError,
    RateLimitedError,
    RetrievalEmptyError,
    SchemaValidationError,
)
from app.core.logging import get_logger
from app.core.schemas import DocType
from app.core.security import Capability, can_handle_doctype
from app.gateway.pipeline import inspect as gateway_inspect

router = APIRouter(prefix="/analysis", tags=["解读"])
log = get_logger("app.api.analysis")

# 契约字段（trace_id / status / interrupt 单独传，避免与 state 重复）
_STATE_FIELDS = set(AnalyzeResponse.model_fields) - {"trace_id", "status", "interrupt"}

# runtime 的错误码 → 异常类型：让 API 层复用统一异常体系，而不是自己拼 HTTP 码
_ERROR_MAP: dict[str, type[FatalError]] = {
    "schema_invalid": SchemaValidationError,
    "image_unreadable": ImageUnreadableError,
    "retrieval_empty": RetrievalEmptyError,
    "extract_all_miss": ExtractionMissError,
    "llm_timeout": LLMTimeoutError,
    "rate_limited": RateLimitedError,
}


def _raise_if_error(result: RunResult) -> None:
    if result.status != "error":
        return
    cls = _ERROR_MAP.get(result.error_code or "")
    message = result.error_message or "内部错误"
    if cls is not None:
        raise cls(message)
    raise FatalError(message)


def _to_response(result: RunResult) -> AnalyzeResponse:
    return AnalyzeResponse(
        trace_id=result.trace_id,
        status=result.status,
        interrupt=result.interrupt,
        **{k: v for k, v in result.state.items() if k in _STATE_FIELDS},
    )


@router.post("", response_model=AnalyzeResponse, dependencies=[Depends(rate_limit)],
             summary="提交一次解读")
async def create_analysis(
    payload: AnalyzeRequest,
    user: UserDep,
    runtime: RuntimeDep,
    trace_id: TraceIdDep,
) -> AnalyzeResponse:
    # 网关在进图之前：质量不合格直接退回，不建图任务、不消耗预算
    gateway = await gateway_inspect(payload.image_refs, payload.question)
    if not gateway.accepted:
        raise QualityRejectedError(
            "部分单据图片质量不合格，请重拍后重新提交",
            detail={"files": gateway.rejected},
        )

    result = await runtime.run(
        question=gateway.question,
        image_refs=payload.image_refs,
        role_level=user.role.value,
        trace_id=trace_id,
    )
    _raise_if_error(result)

    # 单据类型越权：药师不该看到影像报告，按分诊结果再拦一次
    doc_type = result.state.get("doc_type")
    if doc_type and doc_type != DocType.UNKNOWN.value:
        if not can_handle_doctype(user.role, DocType(doc_type)):
            log.info("analysis.doctype_denied", extra={"role": user.role.value, "doc_type": doc_type})
            raise PermissionDeniedError(f"角色 {user.role.value} 不可访问单据类型：{doc_type}")

    return _to_response(result)


@router.get("/stream", summary="SSE：逐节点推送解读进度")
async def stream_analysis(
    question: str,
    user: UserDep,
    runtime: RuntimeDep,
    trace_id: TraceIdDep,
    images: str = "",
) -> EventSourceResponse:
    """`images` 用逗号分隔的文件引用；返回 text/event-stream。"""
    image_refs = [s.strip() for s in images.split(",") if s.strip()]

    async def _events():
        async for event in runtime.stream(
            question=question,
            image_refs=image_refs,
            role_level=user.role.value,
            trace_id=trace_id,
        ):
            name = event.pop("event")
            yield {"event": name, "data": json.dumps(event, ensure_ascii=False)}

    return EventSourceResponse(_events())


@router.get("/{trace_id}", response_model=TraceResponse, summary="查线程状态（断线重连）")
async def get_analysis(
    trace_id: str,
    runtime: RuntimeDep,
    _user: Annotated[CurrentUser, Depends(require(Capability.READ_REPORT))],
) -> TraceResponse:
    snapshot: dict[str, Any] = await runtime.snapshot(trace_id)
    return TraceResponse(
        trace_id=snapshot["trace_id"],
        pending=snapshot["pending"],
        state=snapshot["state"],
    )


@router.post("/{trace_id}/review", response_model=ReviewResponse, summary="人工审核")
async def review_analysis(
    trace_id: str,
    payload: ReviewRequest,
    reviewer: Annotated[CurrentUser, Depends(require(Capability.REVIEW_APPROVE))],
    runtime: RuntimeDep,
) -> ReviewResponse:
    """审核人从 token 取，不使用请求体里的 reviewer（防冒名）。"""
    result = await runtime.resume(
        trace_id,
        action=payload.action,
        note=payload.note,
        reviewer=payload.reviewer or reviewer.user_id,
    )
    _raise_if_error(result)
    exit_info = result.state.get("exit") or {}
    return ReviewResponse(
        trace_id=result.trace_id,
        status=result.status,
        exit=exit_info or None,
        report=result.report,
        interrupt=result.interrupt,
    )


__all__ = ["router"]
