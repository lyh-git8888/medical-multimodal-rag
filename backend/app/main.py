"""FastAPI 入口：装配配置、日志、限流、异常处理与就绪探针。

本阶段（M0）只保证「服务能起来 + 健康检查可信」：
业务路由（上传、对话、审核）随 agent 图完成后在 `app/api/routes/` 中注册，
因此这里**不 import agent 相关模块**，避免图尚未就绪时启动失败。
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import __version__
from app.agent.runtime import get_runtime
from app.api.routes_analysis import router as analysis_router
from app.api.routes_aux import router as aux_router
from app.api.routes_documents import router as documents_router
from app.api.routes_health import meta_router, ops_router
from app.api.routes_reviews import router as reviews_router
from app.core.config import get_settings
from app.core.errors import AppError, ReasonCode
from app.core.logging import get_logger, new_trace_id, set_trace_id, setup_logging
from app.core.rate_limit import get_limiter

log = get_logger("app.main")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    """启动顺序有意如此：配置 → 日志 → 限流器 → 目录自检。

    配置校验失败必须第一个失败（否则后面的日志配置可能用到错误参数）；
    日志一旦就绪，后续任何异常都能被结构化记录。
    """
    settings = get_settings()
    setup_logging(level=settings.log_level, json_mode=settings.log_json)

    # 限流器首次构造会读配置，这里预热，避免第一个请求承担初始化开销
    limiter = get_limiter()

    writable = settings.state_db_path.parent.exists() and settings.vector_index_dir.exists()
    log.info(
        "app.startup",
        extra={
            "app_env": settings.app_env,
            "version": __version__,
            "offline_mode": settings.is_offline,
            "state_db": str(settings.state_db_path),
            "index_version": settings.index_version,
            "dirs_ready": writable,
            "rate_limit": f"{settings.rate_limit_requests}/{settings.rate_limit_window_s}s",
        },
    )
    if not writable:
        # 不阻断启动：只读挂载等环境仍可提供健康检查与文档
        log.warning("app.startup.dirs_missing")

    # 编译状态图并接上 checkpointer（SQLite，失败自动退内存）
    await get_runtime().startup()

    yield

    await get_runtime().shutdown()
    log.info("app.shutdown", extra={"active_limiter_keys": limiter.active_keys})


def create_app() -> FastAPI:
    settings = get_settings()
    is_prod = settings.app_env == "prod"

    app = FastAPI(
        title="多模态医疗辅助诊断与 RAG 智能问答系统",
        version=__version__,
        lifespan=lifespan,
        # 生产关闭交互式文档，减少暴露面
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Trace-Id"],
    )

    @app.middleware("http")
    async def trace_middleware(request: Request, call_next):
        """每个请求生成 trace_id，贯穿网关、图节点与模型调用，并回写响应头。"""
        incoming = request.headers.get("X-Trace-Id")
        trace_id = incoming if incoming and len(incoming) <= 64 else new_trace_id()
        # 存到 request.state：未处理异常由最外层的 ServerErrorMiddleware 接管，
        # 那时 contextvar 已 reset，只能靠这里留下的值把 trace_id 带进 500 日志与响应体
        request.state.trace_id = trace_id
        token = set_trace_id(trace_id)
        try:
            response = await call_next(request)
        finally:
            # 不 reset 会污染复用协程里的后续请求
            from app.core.logging import reset_trace_id

            reset_trace_id(token)
        response.headers["X-Trace-Id"] = trace_id
        return response

    _register_error_handlers(app)
    _register_routes(app)
    return app


def _register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        """业务异常：按 layer 决定状态码，响应体不含堆栈与内部细节。"""
        headers = {}
        if exc.status_code == 429:
            retry_after = exc.detail.get("retry_after")
            if retry_after is not None:
                headers["Retry-After"] = str(int(float(retry_after)) + 1)
        level = logging.WARNING if exc.retryable else logging.ERROR
        # 不能把 to_dict() 直接展开进 extra：其中的 "message" 会与 LogRecord 内置属性冲突
        log.log(level, "request.app_error", extra={"path": request.url.path, "error": exc.to_dict()})
        return JSONResponse(status_code=exc.status_code, content={"ok": False, **exc.to_dict()}, headers=headers)

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        """框架级 4xx/5xx（404、405 等）也走统一响应体，前端只需一套解析逻辑。"""
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "ok": False,
                "code": f"http_{exc.status_code}",
                "layer": "R3",
                "message": str(exc.detail),
                "detail": {},
            },
        )

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        """入参校验失败：只回字段路径与原因，不回显用户原始输入。"""
        fields = [".".join(str(p) for p in err["loc"]) for err in exc.errors()]
        return JSONResponse(
            status_code=422,
            content={
                "ok": False,
                "code": ReasonCode.SCHEMA_INVALID.value,
                "layer": "R3",
                "message": "请求参数不合法",
                "detail": {"fields": fields[:10]},
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_handler(request: Request, exc: Exception) -> JSONResponse:
        """兜底：对外只给原因码，定位靠 trace_id + 服务端日志。"""
        trace_id = getattr(request.state, "trace_id", "-")
        log.error(
            "request.unhandled",
            extra={
                "path": request.url.path,
                "exc_type": type(exc).__name__,
                # 显式覆盖：此处 contextvar 已被 reset，需要回填请求级 trace_id
                "trace_id": trace_id,
            },
            exc_info=True,
        )
        return JSONResponse(
            status_code=500,
            content={
                "ok": False,
                "code": ReasonCode.INTERNAL.value,
                "layer": "R3",
                "message": "服务内部错误，请凭 trace_id 联系管理员",
                "detail": {},
                "trace_id": trace_id,
            },
            headers={"X-Trace-Id": trace_id},
        )


def _register_routes(app: FastAPI) -> None:
    settings = get_settings()

    app.include_router(ops_router)
    app.include_router(meta_router, prefix=settings.api_prefix)
    app.include_router(analysis_router, prefix=settings.api_prefix)
    app.include_router(documents_router, prefix=settings.api_prefix)
    app.include_router(aux_router, prefix=settings.api_prefix)
    app.include_router(reviews_router, prefix=settings.api_prefix)


app = create_app()
