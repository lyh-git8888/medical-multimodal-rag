"""API 依赖：鉴权、限流、trace_id、图运行时。

这一层刻意很薄——真正的判权矩阵在 `core/security.py`，限流算法在 `core/rate_limit.py`，
这里只负责「从请求里取出凭证 → 调对应模块 → 抛标准异常」，
让路由函数只关心业务，不出现任何鉴权样板代码。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Header, Request

from app.agent.runtime import GraphRuntime, get_runtime
from app.core.errors import AuthError, PermissionDeniedError
from app.core.logging import get_logger, new_trace_id
from app.core.rate_limit import get_limiter
from app.core.schemas import DocType
from app.core.security import (
    Capability,
    Role,
    capabilities_of,
    decode_access_token,
    visible_file_scope,
)

log = get_logger("app.api.deps")


@dataclass(frozen=True)
class CurrentUser:
    """请求上下文里的调用者。字段刻意少：够判权即可。"""

    user_id: str
    role: Role

    @property
    def caps(self) -> set[Capability]:
        return capabilities_of(self.role)

    def can(self, capability: Capability) -> bool:
        return capability in self.caps

    def visible(self, doc_type: DocType) -> dict[str, bool]:
        return visible_file_scope(self.role, doc_type)


ANONYMOUS = CurrentUser(user_id="anonymous", role=Role.PATIENT)


def get_trace_id(request: Request) -> str:
    """中间件已写入 `request.state.trace_id`；直接调用（如脚本）时兜底生成。"""
    trace_id = getattr(request.state, "trace_id", None)
    if not trace_id:
        trace_id = new_trace_id()
        request.state.trace_id = trace_id
    return trace_id


async def optional_user(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> CurrentUser:
    """有 token 就解析，没有就按匿名患者处理。"""
    if not authorization:
        return ANONYMOUS

    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise AuthError("Authorization 头格式应为 `Bearer <token>`")

    payload = decode_access_token(token)
    request.state.user_id = payload.sub
    request.state.role = payload.role
    return CurrentUser(user_id=payload.sub, role=payload.role)


async def require_user(
    user: Annotated[CurrentUser, Depends(optional_user)],
) -> CurrentUser:
    """需要登录的接口用它：匿名直接拒。"""
    if user.user_id == ANONYMOUS.user_id:
        raise AuthError("该接口需要登录后访问")
    return user


def require(capability: Capability):
    """依赖工厂：`Depends(require(Capability.READ_REPORT))`。"""

    async def _checker(user: Annotated[CurrentUser, Depends(optional_user)]) -> CurrentUser:
        if user.user_id == ANONYMOUS.user_id:
            raise AuthError("该接口需要登录后访问")
        if not user.can(capability):
            raise PermissionDeniedError(f"角色 {user.role.value} 无权执行 {capability.value}")
        return user

    return _checker


async def rate_limit(
    request: Request,
    user: Annotated[CurrentUser, Depends(optional_user)],
) -> None:
    """按用户限流；匿名按客户端 IP。超限抛 429（R1，可重试）。

    只调用 `acquire()`：它内部「先记账再判定」，不会重复计数。
    """
    key = user.user_id if user.user_id != ANONYMOUS.user_id else (
        request.client.host if request.client else "unknown"
    )
    get_limiter().acquire(key)


async def get_graph_runtime() -> GraphRuntime:
    """图运行时；未初始化说明服务还在启动中，按不可恢复处理。"""
    runtime = get_runtime()
    if not runtime.ready:
        raise RuntimeError("图运行时未初始化")
    return runtime


UserDep = Annotated[CurrentUser, Depends(optional_user)]
AuthedUserDep = Annotated[CurrentUser, Depends(require_user)]
RuntimeDep = Annotated[GraphRuntime, Depends(get_graph_runtime)]
TraceIdDep = Annotated[str, Depends(get_trace_id)]

__all__ = [
    "ANONYMOUS",
    "CurrentUser",
    "UserDep",
    "AuthedUserDep",
    "RuntimeDep",
    "TraceIdDep",
    "require",
    "rate_limit",
    "get_trace_id",
    "get_graph_runtime",
]
