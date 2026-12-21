"""人工审核队列：让审核工作台能拉"待办"，而不是只能凭 trace_id 猜。

权限与 `POST /analysis/{trace_id}/review` 一致（`REVIEW_APPROVE`），
否则"能看队列"就成了"能看到别人待审的患者信息"。

排序策略：**危急值优先，其次最久未处理优先**。
后者是为了防饿死——如果只按时间倒序，低优先级任务会被源源不断的新任务一直压到底。
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.api.deps import RuntimeDep, require
from app.api.models import PendingReview, ReviewListResponse
from app.core.logging import get_logger
from app.core.security import Capability

router = APIRouter(prefix="/reviews", tags=["审核"])
log = get_logger("app.api.reviews")


@router.get(
    "",
    response_model=ReviewListResponse,
    dependencies=[Depends(require(Capability.REVIEW_APPROVE))],
    summary="待审核队列",
)
async def list_reviews(
    runtime: RuntimeDep,
    limit: int = Query(50, ge=1, le=200, description="最多返回条数"),
) -> ReviewListResponse:
    items = await runtime.list_pending(limit=limit)
    log.info("reviews.listed", extra={"count": len(items), "limit": limit})
    return ReviewListResponse(
        total=len(items),
        items=[PendingReview(**item) for item in items],
    )


__all__ = ["router"]
