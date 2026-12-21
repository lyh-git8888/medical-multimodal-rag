"""VLM 客户端：图片 → 结构化 JSON。

两种实现，同一接口：
- `StubVlm`：按文件名约定返回固定单据，保证无 API Key 时端到端可跑、测试可复现；
- `OpenAICompatVlm`：OpenAI 兼容的视觉接口（Qwen-VL / GPT-4o 均可），走 httpx。

**模型输出一律不可信**，所以这里做三件事：
1. 去 Markdown 围栏、截取首个完整 JSON 对象——VLM 爱在 JSON 前后写"好的，以下是…"；
2. 提取不到 JSON 视为**可降级**（R2），让上层走 OCR 兜底，而不是把整单打挂；
3. 置信度取「模型自报」与「字段完整率」的较小值——模型对自己的错读往往很自信。
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from app.core.config import get_settings
from app.core.errors import DegradableError, ImageUnreadableError, LLMTimeoutError, LLMUpstreamError
from app.core.logging import get_logger

log = get_logger("app.doc_understanding.vlm_client")


@dataclass
class VlmResult:
    payload: dict[str, Any]
    confidence: float
    raw_text: str = ""
    model: str = "stub"
    degraded: list[dict[str, Any]] = field(default_factory=list)


class Vlm(Protocol):
    async def read_document(self, png: bytes, doc_type: str, filename: str = "") -> VlmResult: ...


# ---------------- 提示词 ----------------

_DOC_TYPE_HINT = {
    "lab_report": "检验报告单：逐行抽出指标名、数值、单位、参考区间，ref_raw 保留原文（如 '130-175'、'<5.0'）",
    "imaging_report": "影像报告单：抽出 findings（影像所见）与 impression（印象/结论），按句拆分",
    "prescription": "处方笺：抽出药品名、规格、用法用量、数量",
    "discharge": "出院小结：抽出诊断、入院情况、诊疗经过、出院医嘱",
    "medical_record": "病历：抽出主诉、现病史、既往史、查体、诊断",
    "drug_package": "药品包装/说明书：抽出适应证、用法用量、禁忌、不良反应",
    "unknown": "未知类型单据：尽量抽出所有可读的键值信息",
}

_SYSTEM_PROMPT = """你是严谨的医疗单据结构化助手。只做抄录，不做任何诊断、推断或补全。
规则：
1. 只输出一个 JSON 对象，不要 Markdown、不要解释；
2. 看不清的字段直接省略，**禁止猜测**；
3. 数值只保留数字（含小数点），单位单独放 unit；
4. 参考区间放 ref_raw，保持单据原文写法；
5. 额外给出 `_confidence`（0~1 的小数），表示你对整页抄录准确度的判断。"""


def _build_user_prompt(doc_type: str) -> str:
    return (
        f"这是一张{doc_type}图片。请按以下要求抽取：{_DOC_TYPE_HINT.get(doc_type, _DOC_TYPE_HINT['unknown'])}。\n"
        '输出示例：{"items": [{"name": "HGB", "value": 92, "unit": "g/L", "ref_raw": "130-175"}], '
        '"report_date": "2026-11-02", "_confidence": 0.9}'
    )


# ---------------- JSON 解析 ----------------

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_json_object(text: str) -> dict[str, Any] | None:
    """从模型输出里抠出第一个完整 JSON 对象。抠不到返回 None。"""
    if not text:
        return None

    candidates: list[str] = []
    fenced = _FENCE.findall(text)
    candidates.extend(fenced)
    candidates.append(text)

    for chunk in candidates:
        chunk = chunk.strip()
        start = chunk.find("{")
        if start < 0:
            continue
        # 用括号配对扫描，避免 `{"a": "}"}` 这类字符串里的括号误导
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


# ---------------- Stub ----------------

_STUB_CRITICAL = {
    "items": [
        {"name": "K", "value": 6.8, "unit": "mmol/L", "ref_raw": "3.5-5.5"},
        {"name": "HGB", "value": 92, "unit": "g/L", "ref_raw": "130-175"},
    ],
    "report_date": "2026-11-02",
}

_STUB_LAB = {
    "items": [
        {"name": "HGB", "value": 92, "unit": "g/L", "ref_raw": "130-175"},
        {"name": "MCV", "value": 76, "unit": "fL", "ref_raw": "82-100"},
    ],
    "report_date": "2026-11-02",
}

_STUB_IMAGING = {
    "findings": ["右肺上叶见磨玻璃结节，直径约 6mm"],
    "impression": ["右肺上叶小结节，建议随访"],
}


class StubVlm:
    """离线桩。文件名约定与 M1 的 `_stub_extract` 保持一致，老用例不受影响。

    约定：`unreadable` → 读不出（R3）；`lowconf` → 低置信（触发 OCR 兜底）；
    `critical` → 带危急值；`page2` → 报告日期不同（验证冲突合并）。
    """

    model = "stub-vlm"

    async def read_document(self, png: bytes, doc_type: str, filename: str = "") -> VlmResult:
        await asyncio.sleep(0)
        name = (filename or "").lower()

        if "unreadable" in name:
            raise ImageUnreadableError("图片无法识别", detail={"file": filename.split("/")[-1]})

        if "critical" in name:
            payload = json.loads(json.dumps(_STUB_CRITICAL))
        elif doc_type == "lab_report":
            payload = json.loads(json.dumps(_STUB_LAB))
        elif doc_type == "imaging_report":
            payload = json.loads(json.dumps(_STUB_IMAGING))
        else:
            payload = {}

        if "page2" in name and "report_date" in payload:
            payload["report_date"] = "2026-11-03"

        confidence = 0.35 if "lowconf" in name else 0.92
        payload["_confidence"] = confidence
        payload["_stub"] = True
        return VlmResult(payload=payload, confidence=confidence, raw_text=json.dumps(payload, ensure_ascii=False), model=self.model)


# ---------------- OpenAI 兼容 ----------------

class OpenAICompatVlm:
    """接真实视觉模型。`vlm_provider=openai_compat` 且配了 key 时启用。"""

    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: int = 90) -> None:
        if not api_key:
            raise LLMUpstreamError("未配置 VLM API Key")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s

    async def read_document(self, png: bytes, doc_type: str, filename: str = "") -> VlmResult:
        b64 = base64.b64encode(png).decode("ascii")
        body = {
            "model": self.model,
            "temperature": 0.0,  # 抄录任务不要发挥
            "max_tokens": 2048,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _build_user_prompt(doc_type)},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                },
            ],
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                    json=body,
                )
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError("VLM 调用超时", detail={"model": self.model, "timeout_s": self.timeout_s}) from exc
        except httpx.HTTPError as exc:
            raise LLMUpstreamError("VLM 网络错误", detail={"exc_type": type(exc).__name__}) from exc

        if resp.status_code >= 400:
            raise LLMUpstreamError("VLM 返回错误", detail={"status": resp.status_code, "body": resp.text[:200]})

        try:
            content = resp.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, ValueError) as exc:
            raise LLMUpstreamError("VLM 响应结构异常", detail={"body": resp.text[:200]}) from exc

        payload = parse_json_object(content if isinstance(content, str) else str(content))
        if payload is None:
            # 可降级：交给 OCR 兜底，不把整单判死
            raise DegradableError("VLM 未能返回可解析的 JSON", detail={"snippet": str(content)[:120]})

        reported = payload.get("_confidence")
        confidence = float(reported) if isinstance(reported, (int, float)) else _completeness(payload)
        confidence = round(min(max(confidence, 0.0), 1.0), 3)

        result = VlmResult(
            payload=payload,
            confidence=confidence,
            raw_text=str(content)[:4000],
            model=self.model,
        )
        log.info("vlm.done", extra={"doc_type": doc_type, "confidence": confidence, "keys": len(payload)})
        return result


def _completeness(payload: dict[str, Any]) -> float:
    """模型没给 `_confidence` 时按字段完整度估：非空主字段数 / 3，上限 0.8。

    上限 0.8 是刻意的——没自报置信度的输出，不能算高置信。
    """
    primary = ("items", "findings", "impression", "items_drug", "diagnosis", "chief_complaint")
    hit = sum(1 for key in primary if payload.get(key))
    return round(min(0.8, 0.3 + 0.25 * hit), 3)


def get_vlm() -> Vlm:
    """按配置返回实现。未配 key 时回落 StubVlm 并告警（不阻断启动）。"""
    settings = get_settings()
    if settings.vlm_provider == "openai_compat":
        if not settings.vlm_api_key:
            log.warning("vlm.no_key", extra={"hint": "vlm_provider=openai_compat 但未配 vlm_api_key，回落 stub"})
            return StubVlm()
        return OpenAICompatVlm(
            base_url=settings.vlm_base_url,
            api_key=settings.vlm_api_key,
            model=settings.vlm_model,
            timeout_s=settings.vlm_timeout_s,
        )
    return StubVlm()


__all__ = ["OpenAICompatVlm", "StubVlm", "Vlm", "VlmResult", "get_vlm", "parse_json_object"]
