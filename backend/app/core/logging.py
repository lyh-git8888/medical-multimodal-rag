"""结构化日志：JSON 输出 + trace_id 贯穿 + 敏感信息脱敏。

三条纪律（对应 docs/03 §4.6、§4.7）：
1. **不落原文**：患者姓名、手机号、身份证、病历号、地址一律掩码；长文本只留长度与哈希；
2. **trace_id 贯穿**：请求入口生成一次，图内每个节点、每次模型调用共用同一个；
3. **可回放**：日志里带节点名、耗时、预算余量，排查不靠复现。

实现用标准库 logging，不引第三方日志框架：少一个依赖，也避免和 uvicorn 的日志配置打架。
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import sys
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Generator

# 当前请求的 trace_id；未设置时为 "-"，表示不在请求上下文内（如脚本、启动阶段）
_TRACE_ID: contextvars.ContextVar[str] = contextvars.ContextVar("trace_id", default="-")

# 精确匹配即为敏感（患者姓名、联系方式、凭证）
_SENSITIVE_KEYS = {
    "name",
    "patient_name",
    "real_name",
    "phone",
    "mobile",
    "tel",
    "id_card",
    "idcard",
    "mrn",
    "medical_record_no",
    "inpatient_no",
    "address",
    "api_key",
    "apikey",
    "token",
    "access_token",
    "secret",
    "password",
    "authorization",
    "jwt",
    "raw_extract",  # 抽取原文整体不入日志，只入加密后的 state
}
# 前缀命中同样按敏感处理，覆盖 patient_xxx / privacy_xxx 这类命名
_SENSITIVE_PREFIXES = ("patient_", "privacy_")

# 单条字符串超过该长度就不再落内容，改落长度 + 哈希
_MAX_TEXT = 120

# LogRecord 自带属性，不能当作业务字段
_STD_ATTRS = {
    "name", "msg", "args", "levelname", "levelno", "pathname", "filename", "module",
    "exc_info", "exc_text", "stack_info", "lineno", "funcName", "created", "msecs",
    "relativeCreated", "thread", "threadName", "processName", "process", "taskName",
    "message", "asctime",
}

_configured = False


def new_trace_id() -> str:
    """生成 16 位十六进制 trace_id。"""
    return uuid.uuid4().hex[:16]


def current_trace_id() -> str:
    return _TRACE_ID.get()


def set_trace_id(trace_id: str) -> contextvars.Token:
    return _TRACE_ID.set(trace_id)


def reset_trace_id(token: contextvars.Token) -> None:
    _TRACE_ID.reset(token)


@contextmanager
def trace_context(trace_id: str | None = None) -> Generator[str, None, None]:
    """在 with 块内绑定 trace_id，退出时恢复原值。

    用法：`with trace_context() as tid: ...`，异步任务里同样有效（contextvar 随 Task 复制）。
    """
    tid = trace_id or new_trace_id()
    token = _TRACE_ID.set(tid)
    try:
        yield tid
    finally:
        _TRACE_ID.reset(token)


# --------------------------------------------------------------------------
# 脱敏
# --------------------------------------------------------------------------
def _is_sensitive(key: str) -> bool:
    lowered = key.lower()
    return lowered in _SENSITIVE_KEYS or lowered.startswith(_SENSITIVE_PREFIXES)


def _mask(value: Any) -> str:
    """掩码：保留极少量字符用于人工核对，其余不可逆。"""
    text = str(value)
    if len(text) <= 4:
        return "***"
    return f"{text[:2]}***{text[-2:]}"


def _text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:8]


def redact(value: Any, key: str = "", depth: int = 0) -> Any:
    """递归脱敏。深度上限 4，避免异常结构导致递归爆栈。"""
    if depth > 4:
        return "<depth-limit>"

    if key and _is_sensitive(key):
        return _mask(value) if value not in (None, "") else value

    if isinstance(value, dict):
        return {str(k): redact(v, str(k), depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item, key, depth + 1) for item in value]
    if isinstance(value, str):
        if len(value) > _MAX_TEXT:
            # 只落长度与哈希：既能定位「是不是同一段文本」，又不泄露内容
            return f"<text len={len(value)} sha256={_text_digest(value)}>"
        return value
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact(str(value), key, depth + 1)


class JsonFormatter(logging.Formatter):
    """一行一条 JSON；业务字段通过 `extra` 传入，自动脱敏。"""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
            "trace_id": current_trace_id(),
        }
        for attr, value in record.__dict__.items():
            if attr in _STD_ATTRS or attr.startswith("_"):
                continue
            payload[attr] = redact(value, attr)

        if record.exc_info:
            exc = record.exc_info[1]
            # 只留异常类型与首行，堆栈走 DEBUG，避免把参数里的患者信息写进日志
            payload["exc"] = {
                "type": type(exc).__name__,
                "msg": str(exc).splitlines()[0][:200] if exc else "",
            }
        try:
            return json.dumps(payload, ensure_ascii=False, default=str)
        except (TypeError, ValueError):  # 极端结构兜底，日志不能反过来把请求打挂
            return json.dumps({"level": record.levelname, "event": record.getMessage(), "log_error": "serialize_failed"}, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    """开发态可读格式，带 trace_id 前缀。"""

    def format(self, record: logging.LogRecord) -> str:
        base = f"{self.formatTime(record, '%H:%M:%S')} {record.levelname:<7} [{current_trace_id()}] {record.name}: {record.getMessage()}"
        extras = {
            k: redact(v, k)
            for k, v in record.__dict__.items()
            if k not in _STD_ATTRS and not k.startswith("_")
        }
        if extras:
            base += " | " + " ".join(f"{k}={v}" for k, v in extras.items())
        if record.exc_info and record.exc_info[1]:
            base += f"\n  ↳ {type(record.exc_info[1]).__name__}: {record.exc_info[1]}"
        return base


def setup_logging(level: str = "INFO", json_mode: bool = True) -> None:
    """初始化根日志。幂等：重复调用（如 uvicorn reload）不会叠加 handler。"""
    global _configured
    root = logging.getLogger()
    if _configured and root.handlers:
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter() if json_mode else TextFormatter())

    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # 三方库降噪：httpx 每次调用都打一行，会把节点日志冲掉
    for noisy in ("httpx", "httpcore", "urllib3", "openai", "jieba"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """取 logger。业务字段用 `logger.info("event", extra={...})` 传入。"""
    return logging.getLogger(name)


@contextmanager
def log_span(logger: logging.Logger, event: str, **fields: Any) -> Generator[dict[str, Any], None, None]:
    """记录一段执行的耗时与结果，异常时带上分层与原因码后原样抛出。

    用法：
        with log_span(log, "node.run", node="retrieve") as span:
            span["budget_left"] = 2
    """
    import time

    from app.core.errors import classify_exception, to_reason_code

    started = time.perf_counter()
    extra = dict(fields)
    try:
        yield extra
    except Exception as exc:
        logger.error(
            f"{event}.failed",
            extra={
                **extra,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
                "layer": classify_exception(exc).value,
                "reason": to_reason_code(exc).value,
            },
            exc_info=True,
        )
        raise
    else:
        logger.info(
            f"{event}.ok",
            extra={**extra, "elapsed_ms": round((time.perf_counter() - started) * 1000, 1)},
        )
