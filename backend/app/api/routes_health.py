"""运维端点：存活、就绪、运行态元信息。

区分三个探针的语义：
- `/healthz` **不查任何依赖**，进程活着就是 200——容器重启不该因为数据库抖动被 K8s 误杀；
- `/readyz` 查"能不能接活"，图未编译、目录不可写都算未就绪（503）；
- `/api/v1/meta` 给前端与联调用的运行态摘要，**不含任何密钥**。
"""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app import __version__
from app.agent.runtime import get_runtime
from app.api.models import MetaResponse
from app.core.config import get_settings
from app.core.errors import ReasonCode
from app.core.schemas import DocType

ops_router = APIRouter(tags=["运维"])
meta_router = APIRouter(tags=["运维"])


@ops_router.get("/healthz", summary="存活探针")
async def healthz() -> dict[str, object]:
    return {"ok": True, "version": __version__}


@ops_router.get("/readyz", summary="就绪探针")
async def readyz() -> JSONResponse:
    settings = get_settings()
    checks: dict[str, object] = {
        "config": True,
        "state_dir": settings.state_db_path.parent.exists(),
        "index_dir": settings.vector_index_dir.exists(),
        "upload_dir": settings.upload_dir.exists(),
        # 图必须编译成功才算能接活：否则所有解读请求都会 500
        "graph": get_runtime().ready,
        "offline_mode": settings.is_offline,
    }
    ready = all(bool(checks[key]) for key in ("config", "state_dir", "index_dir", "graph"))
    return JSONResponse(status_code=200 if ready else 503, content={"ok": ready, "checks": checks})


@meta_router.get("/meta", response_model=MetaResponse, summary="运行态元信息")
async def meta() -> MetaResponse:
    settings = get_settings()
    return MetaResponse(
        version=__version__,
        offline_mode=settings.is_offline,
        budget=settings.budget_defaults,
        confidence_thresholds={"high": settings.conf_high, "mid": settings.conf_mid},
        confidence_weights=settings.confidence_weights,
        doc_types=[item.value for item in DocType],
        reasons=[item.value for item in ReasonCode],
    )


__all__ = ["ops_router", "meta_router"]
