"""鉴权与分级权限（① 网关的第一个环节）。

两件事：
1. **凭证**：JWT 签发与校验，固定算法、强制 exp / iat / sub、30s 时钟偏移容忍；
2. **权限**：角色 × 能力矩阵。判权只认能力，不认"哪个接口"，
   这样新增接口时不会漏判——没有对应能力的角色一律 403。

设计取舍：角色只用来推导能力集合，业务代码只调 `require_capability(role, cap)`。
以后要加"药师看处方但看不到影像报告"这类规则，只改这里的矩阵。
"""

from __future__ import annotations

import hmac
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any

import jwt
from pydantic import BaseModel, ConfigDict, Field

from app.core.config import get_settings
from app.core.errors import AuthError, PermissionDeniedError
from app.core.schemas import DocType

# 允许的时钟偏移，避免前后端机器时间轻微不一致导致误判过期
_CLOCK_LEEWAY_S = 30


class Role(str, Enum):
    PATIENT = "patient"        # 患者本人：只看自己单据的结论
    NURSE = "nurse"            # 护士：可看文书与字段，不做诊断性判断
    DOCTOR = "doctor"          # 医生：全量可见
    PHARMACIST = "pharmacist"  # 药师：处方与说明书为主
    ADMIN = "admin"            # 管理员：额外可重建索引、热加载模板


class Capability(str, Enum):
    """能力粒度：接口只声明自己需要哪种能力。"""

    READ_DOC = "read_doc"              # 查看单据基础信息（类型、时间、上传者）
    READ_FIELDS = "read_fields"        # 查看结构化字段（含参考区间与异常标记）
    READ_REPORT = "read_report"        # 查看三段式报告
    READ_EVIDENCE = "read_evidence"    # 查看引用证据原文片段与页码
    READ_AUDIT = "read_audit"          # 查看调阅审计
    REVIEW_APPROVE = "review_approve"  # 人工审核（确认 / 驳回）
    REBUILD_INDEX = "rebuild_index"    # 重建知识库索引
    MANAGE_TEMPLATE = "manage_template"  # 模板热加载


# 角色 → 能力。矩阵是唯一判权来源。
_ROLE_CAPS: dict[Role, set[Capability]] = {
    Role.PATIENT: {Capability.READ_DOC, Capability.READ_FIELDS, Capability.READ_REPORT},
    Role.NURSE: {
        Capability.READ_DOC, Capability.READ_FIELDS,
        Capability.READ_REPORT, Capability.READ_EVIDENCE,
    },
    Role.DOCTOR: {
        Capability.READ_DOC, Capability.READ_FIELDS, Capability.READ_REPORT,
        Capability.READ_EVIDENCE, Capability.READ_AUDIT, Capability.REVIEW_APPROVE,
    },
    Role.PHARMACIST: {
        Capability.READ_DOC, Capability.READ_FIELDS,
        Capability.READ_REPORT, Capability.READ_EVIDENCE, Capability.REVIEW_APPROVE,
    },
    Role.ADMIN: set(Capability),
}

# 角色 → 可处理的单据类型。药师只看处方与药盒，避免越权浏览影像报告。
_ROLE_DOCS: dict[Role, set[DocType]] = {
    Role.PATIENT: {DocType.LAB_REPORT, DocType.IMAGING_REPORT},
    Role.NURSE: {
        DocType.LAB_REPORT, DocType.IMAGING_REPORT,
        DocType.MEDICAL_RECORD, DocType.DISCHARGE, DocType.PRESCRIPTION,
    },
    Role.DOCTOR: set(DocType) - {DocType.UNKNOWN},
    Role.PHARMACIST: {
        DocType.PRESCRIPTION, DocType.DRUG_PACKAGE,
        DocType.MEDICAL_RECORD, DocType.LAB_REPORT,
    },
    Role.ADMIN: set(DocType),
}


class TokenPayload(BaseModel):
    """JWT 载荷。字段名与 pyjwt 标准声明保持一致。"""

    model_config = ConfigDict(extra="ignore")

    sub: str                     # 用户 / 会话标识
    role: Role
    exp: int                     # 过期时间（Unix 秒）
    iat: int = 0
    jti: str = ""                # 单次登录标识，便于吊销
    scopes: list[str] = Field(default_factory=list)


def create_access_token(
    subject: str,
    role: Role,
    *,
    scopes: list[str] | None = None,
    ttl_minutes: int | None = None,
) -> str:
    """签发 access token。ttl 默认取配置，长度由 JWT_EXPIRE_MINUTES 控制。"""
    settings = get_settings()
    now = datetime.now(timezone.utc)
    ttl = ttl_minutes if ttl_minutes is not None else settings.jwt_expire_minutes
    payload = {
        "sub": subject,
        "role": role.value,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=ttl)).timestamp()),
        "jti": f"{subject}-{int(now.timestamp())}",
        "scopes": scopes or [],
        "type": "access",
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str) -> TokenPayload:
    """校验并解析 token。任何问题都转成 AuthError，不把 pyjwt 的异常泄给上层。"""
    settings = get_settings()
    try:
        raw: dict[str, Any] = jwt.decode(
            token,
            settings.jwt_secret,
            # 算法白名单写死：不允许调用方指定 alg，杜绝 alg=none 攻击
            algorithms=[settings.jwt_algorithm],
            options={"require": ["exp", "iat", "sub"]},
            leeway=_CLOCK_LEEWAY_S,
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthError("凭证已过期，请重新登录") from exc
    except jwt.InvalidTokenError as exc:
        # 原因不细分（签名错 / 格式错 / 缺字段统一提示），避免给攻击者反馈
        raise AuthError("凭证无效") from exc

    if raw.get("type") != "access":
        raise AuthError("凭证类型不正确")

    try:
        return TokenPayload(**raw)
    except Exception as exc:  # 角色值非法或字段缺失
        raise AuthError("凭证内容不合法") from exc


def capabilities_of(role: Role) -> set[Capability]:
    caps = _ROLE_CAPS.get(role)
    if caps is None:
        raise PermissionDeniedError(f"未知角色：{role}")
    return set(caps)


def require_capability(role: Role, capability: Capability) -> None:
    """无该能力即抛 403。所有接口在进入业务逻辑前调用。"""
    if capability not in capabilities_of(role):
        raise PermissionDeniedError(f"角色 {role.value} 无权执行：{capability.value}")


def can_handle_doctype(role: Role, doc_type: DocType) -> bool:
    return doc_type in _ROLE_DOCS.get(role, set())


def require_doctype(role: Role, doc_type: DocType) -> None:
    """单据类型越权：药师访问影像报告即在此拦下。"""
    if not can_handle_doctype(role, doc_type):
        raise PermissionDeniedError(f"角色 {role.value} 不可访问单据类型：{doc_type.value}")


def verify_admin_token(token: str) -> None:
    """管理端接口的兜底凭证：与 JWT 独立，用常量时间比较防时序侧信道。"""
    settings = get_settings()
    if not token or not hmac.compare_digest(token, settings.admin_token):
        raise AuthError("管理端凭证无效")


def visible_file_scope(role: Role, doc_type: DocType) -> dict[str, bool]:
    """给前端/响应组装用的可见性摘要，避免前端自己硬编码角色判断。"""
    require_doctype(role, doc_type)
    caps = capabilities_of(role)
    return {
        "fields": Capability.READ_FIELDS in caps,
        "report": Capability.READ_REPORT in caps,
        "evidence": Capability.READ_EVIDENCE in caps,
        "audit": Capability.READ_AUDIT in caps,
        # 患者端不暴露原始抽取文本（可能含他人信息与院内字段）
        "raw_extract": Capability.READ_AUDIT in caps,
    }


__all__ = [
    "Role", "Capability", "TokenPayload",
    "create_access_token", "decode_access_token",
    "capabilities_of", "require_capability", "can_handle_doctype", "require_doctype",
    "verify_admin_token", "visible_file_scope",
]
