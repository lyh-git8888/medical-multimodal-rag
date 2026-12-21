"""LLM 客户端抽象 + 实现。

三种实现、同一接口：
- `StubLLM`：按场景返回确定性 JSON，保证无 Key 时端到端可跑、测试可复现；
- `OpenAICompatLLM`：OpenAI 兼容协议（DeepSeek / Qwen / GPT 均走这个），走 httpx；
- `DeepSeekLLM`：OpenAI 兼容的别名（base_url/model 默认值不同）。

**关键纪律**：任何客户端异常都抛 `RetryableError` / `DegradableError`，**绝不**抛裸异常——
调用方（各节点）会根据异常类型决定是 R1 重试还是 R2 降级到规则 stub。
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Protocol

import httpx
from tenacity import (
    AsyncRetrying,
    RetryError,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.config import get_settings
from app.core.errors import (
    AppError,
    DegradableError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMUpstreamError,
    NetworkError,
    RetryableError,
)
from app.core.logging import get_logger

log = get_logger("app.llm.client")


# --------------------------------------------------------------------------
# Protocol + 数据类
# --------------------------------------------------------------------------

@dataclass
class LLMResult:
    content: str                 # 原始回答（可能含 Markdown 围栏 / 解释）
    text: str                    # 清洗后的主文本（去掉围栏）
    json: dict[str, Any] | None  # 若能解析出 JSON，这里就是；否则 None
    model: str = ""
    usage: dict[str, int] = field(default_factory=dict)  # 近似估算

    @property
    def ok(self) -> bool:
        return bool(self.text)


class LLM(Protocol):
    model: str

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        response_json: bool = False,
        max_tokens: int = 2048,
    ) -> LLMResult: ...


# --------------------------------------------------------------------------
# JSON 容错解析（与 vlm_client 复用同一套逻辑，但放在这里避免循环依赖）
# --------------------------------------------------------------------------

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_json_object(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    candidates: list[str] = []
    candidates.extend(_FENCE.findall(text))
    candidates.append(text)
    for chunk in candidates:
        chunk = chunk.strip()
        start = chunk.find("{")
        if start < 0:
            continue
        depth, in_str, escape = 0, False, False
        for idx in range(start, len(chunk)):
            char = chunk[idx]
            if in_str:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_str = False
                continue
            if char == '"':
                in_str = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(chunk[start : idx + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(parsed, dict):
                        return parsed
                    break
    return None


def strip_fence(text: str) -> str:
    if not text:
        return ""
    fenced = _FENCE.search(text)
    if fenced:
        return fenced.group(1).strip()
    return text.strip()


# --------------------------------------------------------------------------
# Stub
# --------------------------------------------------------------------------

class StubLLM:
    """离线桩。`scene` 字段让不同节点返回各自形状——reason 返回 hypotheses，verify 返回 verification。

    这里**不模拟真实推理**，只返回结构正确、能被节点消费的 JSON，
    让整条链路在没接真模型时就能跑通到出口。
    """

    model = "stub-llm"

    _SCENE_DEFAULTS: dict[str, dict[str, Any]] = {
        "reason": {
            "hypotheses": [
                {
                    "claim": "示例指标偏低",
                    "conclusion": "示例指标偏低（3.2 mmol/L），建议结合临床判断",
                    "confidence": 0.75,
                    "support_evidence": [],
                    "missing_evidence": [],
                }
            ]
        },
        "report": {
            "finding": "示例解读文本",
            "advice": [],
            "contraindications": [],
        },
        "verify": {
            "per_claim": [{"claim_id": "finding-0", "supported": True, "score": 0.9}],
            "support_ratio": 1.0,
        },
    }

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        response_json: bool = False,
        max_tokens: int = 2048,
    ) -> LLMResult:
        await asyncio.sleep(0)  # 让图的异步控制流保持一致
        # 从最后一条 user 消息里找 scene= 标记（调用方负责写进去）
        last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        scene_match = re.search(r"<scene=(\w+)>", last_user)
        scene = scene_match.group(1) if scene_match else "reason"
        json_obj = self._SCENE_DEFAULTS.get(scene, self._SCENE_DEFAULTS["reason"])
        text = json.dumps(json_obj, ensure_ascii=False)
        return LLMResult(content=text, text=text, json=json_obj, model=self.model)


# --------------------------------------------------------------------------
# OpenAI 兼容（DeepSeek / SiliconFlow / 任何 chat/completions 端点）
# --------------------------------------------------------------------------

class OpenAICompatLLM:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout_s: int = 60,
        max_retries: int = 3,
    ) -> None:
        if not api_key:
            raise AppError("LLM API Key 未配置", code="llm_no_key")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        response_json: bool = False,
        max_tokens: int = 2048,
    ) -> LLMResult:
        temperature = temperature if temperature is not None else get_settings().llm_temperature

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_json:
            payload["response_format"] = {"type": "json_object"}

        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(self.max_retries),
                wait=wait_exponential(multiplier=1, min=1, max=10),
                retry=retry_if_exception_type((RetryableError,)),
                reraise=True,
            ):
                with attempt:
                    return await self._do_chat(payload)
        except RetryError as exc:
            last = exc.last_attempt.exception()
            log.warning("llm.retries_exhausted", extra={"model": self.model, "last_error": type(last).__name__})
            raise last from exc

    async def _do_chat(self, payload: dict[str, Any]) -> LLMResult:
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError("LLM 调用超时", detail={"model": self.model, "timeout_s": self.timeout_s}) from exc
        except httpx.HTTPError as exc:
            raise NetworkError("LLM 网络错误", detail={"exc_type": type(exc).__name__}) from exc

        if resp.status_code == 429:
            raise LLMRateLimitError("LLM 限流", detail={"status": 429})
        if resp.status_code >= 500:
            raise LLMUpstreamError("LLM 服务端错误", detail={"status": resp.status_code})
        if resp.status_code >= 400:
            # 非 429/5xx 的 4xx 一般是请求格式错，重试没意义 → 降级
            raise DegradableError("LLM 请求错误", detail={"status": resp.status_code, "body": resp.text[:200]})

        try:
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, ValueError) as exc:
            raise LLMUpstreamError("LLM 响应结构异常", detail={"body": resp.text[:200]}) from exc

        text = strip_fence(content if isinstance(content, str) else str(content))
        json_obj = parse_json_object(text)
        usage = data.get("usage") or {}

        result = LLMResult(
            content=content if isinstance(content, str) else str(content),
            text=text,
            json=json_obj,
            model=data.get("model", self.model),
            usage={k: int(v) for k, v in usage.items() if isinstance(v, (int, float))},
        )
        log.info(
            "llm.done",
            extra={
                "model": result.model,
                "tokens": usage.get("total_tokens", 0),
                "json_parsed": result.json is not None,
            },
        )
        return result


# DeepSeek 是 OpenAI 兼容的别名
DeepSeekLLM = OpenAICompatLLM


# --------------------------------------------------------------------------
# 入口
# --------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_llm() -> LLM:
    """按配置返回实现。未配 Key 回落 StubLLM 并告警（不阻断启动）。"""

    settings = get_settings()
    provider = settings.llm_provider
    if provider == "stub":
        return StubLLM()

    if not settings.llm_api_key:
        log.warning("llm.no_key", extra={"provider": provider, "hint": "llm_api_key 未配，回落 stub"})
        return StubLLM()

    if provider in ("openai_compat", "deepseek"):
        return OpenAICompatLLM(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            timeout_s=settings.llm_timeout_s,
            max_retries=settings.llm_max_retries,
        )

    log.warning("llm.unknown_provider", extra={"provider": provider})
    return StubLLM()


__all__ = [
    "DeepSeekLLM",
    "LLM",
    "LLMResult",
    "OpenAICompatLLM",
    "StubLLM",
    "get_llm",
    "parse_json_object",
    "strip_fence",
]
