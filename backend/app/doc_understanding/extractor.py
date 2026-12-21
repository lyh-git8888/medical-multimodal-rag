"""单页抽取编排：预处理 → VLM →（置信不足时）OCR 兜底。

为什么把 OCR 放在这里而不是 doc 节点里：
OCR 的触发条件是"这一页 VLM 没读准"，这是**页级**判断。放到节点上就等于
「整单置信度低才给第一页补 OCR」，多页单据里那一页仍然空着。

两条纪律：
1. **VLM 失败可降级、不可读不可降级**：模型超时（R1）与 JSON 解析失败（R2）往上抛不同异常，
   前者由图重试，后者用 OCR 顶上；图片本身解码失败才是 R3；
2. **OCR 只补不覆盖**：VLM 已给出的字段一律不动，OCR 只填空缺，
   因为版式理解上 VLM 更强，OCR 强在"字面不会瞎编"。
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.core.errors import DegradableError
from app.core.logging import get_logger
from app.doc_understanding.ocr_engine import ocr_image
from app.doc_understanding.preprocess import preprocess
from app.doc_understanding.vlm_client import get_vlm

log = get_logger("app.doc_understanding.extractor")

# 形如 "HGB 92 g/L 130-175"、"血钾 6.8 mmol/L 3.5~5.5 ↑"
_ROW = re.compile(
    r"^\s*(?P<name>[A-Za-z\u4e00-\u9fa5][\w\u4e00-\u9fa5()（）./-]{0,19})\s+"
    r"(?P<value>[<>]?\s*[-+]?\d+(?:\.\d+)?)\s*"
    r"(?P<unit>[A-Za-zμ%][\w/%^×.·]*)?\s*"
    r"(?P<ref>[-+]?\d+(?:\.\d+)?\s*[-~—–]\s*[-+]?\d+(?:\.\d+)?|[<>]\s*\d+(?:\.\d+)?)?"
)
# 参考区间里常见的分隔符写法
_REF_SPLIT = re.compile(r"[-~—–]")


@dataclass
class PageExtract:
    """一页的抽取结果。`page` 从 1 开始，用于合并时判定"后页覆盖"。"""

    ref: str
    page: int
    payload: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    source: str = "vlm"  # vlm | ocr
    model: str = ""
    ocr_used: bool = False
    degraded: list[dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.payload)


def harvest_items(text: str) -> list[dict[str, Any]]:
    """从 OCR 文本里捞出"指标行"。这是兜底中的兜底，宁可少捞也不要捞错。

    只认「名称 数值 [单位] [区间]」这一种形态；`name` 长度限制在 20 字内，
    避免把整句"建议结合临床进一步检查"当成指标名。
    """
    items: list[dict[str, Any]] = []
    for line in (text or "").splitlines():
        match = _ROW.match(line)
        if not match:
            continue
        name = match.group("name").strip(" .:：")
        if not name or name.isdigit():
            continue
        raw_value = match.group("value").replace(" ", "")
        item: dict[str, Any] = {"name": name}
        if raw_value.startswith(("<", ">")):
            item["value_text"] = raw_value
        else:
            try:
                item["value"] = float(raw_value)
            except ValueError:
                continue
        unit = (match.group("unit") or "").strip()
        if unit:
            item["unit"] = unit
        ref = (match.group("ref") or "").strip()
        if ref:
            item["ref_raw"] = ref
        items.append(item)
    return items


def _needs_ocr(confidence: float, payload: dict[str, Any], threshold: float) -> bool:
    """触发条件：置信度不足，或压根没抽到任何主字段。

    第二个条件容易被忽略：模型可能自报 0.95 却返回 `{}`（拒答也算"自信"）。
    """
    if confidence < threshold:
        return True
    return not any(payload.get(key) for key in ("items", "findings", "impression", "diagnosis"))


async def extract_page(ref: str, doc_type: str, page: int = 1) -> PageExtract:
    """抽一页。图不可读抛 `ImageUnreadableError`，其余失败都降级处理。"""
    from app.api.routes_documents import resolve_ref

    settings = get_settings()
    path: Path = resolve_ref(ref)
    prepared = await asyncio.to_thread(preprocess, path)
    vlm = get_vlm()

    degraded: list[dict[str, Any]] = []
    payload: dict[str, Any] = {}
    confidence = 0.0
    source = "vlm"
    model = ""

    try:
        result = await vlm.read_document(prepared.png_bytes(), doc_type, filename=ref)
        payload, confidence, model = result.payload, result.confidence, result.model
    except DegradableError as exc:
        # VLM 回了不可解析的内容：降级到 OCR，不让整单失败
        degraded.append({"node": "doc", "code": "vlm_unparsable", "layer": "R2", "detail": {"reason": str(exc)[:120]}})
        payload, confidence, model = {}, 0.0, getattr(vlm, "model", "")

    ocr_used = False
    if _needs_ocr(confidence, payload, settings.ocr_min_conf):
        ocr = await ocr_image(prepared)
        if not ocr.available:
            degraded.append({"node": "doc", "code": "ocr_unavailable", "layer": "R2", "detail": {"ocr_enabled": settings.ocr_enabled}})
        elif not ocr.ok:
            degraded.append({"node": "doc", "code": "ocr_empty", "layer": "R2", "detail": {"ref": ref.split("/")[-1]}})
        else:
            ocr_used = True
            harvested = harvest_items(ocr.text)
            if harvested:
                # 只补空缺：VLM 已有 items 时，把 OCR 捞到的新指标追加进去（按名去重）
                existing = {str(item.get("name")) for item in payload.get("items") or [] if isinstance(item, dict)}
                extra = [item for item in harvested if item["name"] not in existing]
                if extra:
                    payload = {**payload, "items": [*(payload.get("items") or []), *extra]}
            if not payload:
                source = "ocr"
                confidence = ocr.mean_conf  # 没经过 VLM，置信度只能取 OCR 行均值

    return PageExtract(
        ref=ref,
        page=page,
        payload=payload,
        confidence=round(confidence, 3),
        source=source,
        model=model,
        ocr_used=ocr_used,
        degraded=degraded,
    )


async def extract_pages(refs: list[str], doc_type: str) -> list[PageExtract]:
    """多页并行的薄封装。**不吞异常**：单页失败由调用方决定是 R2 还是 R3。"""
    tasks = [extract_page(ref, doc_type, page=index) for index, ref in enumerate(refs, start=1)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    pages: list[PageExtract] = []
    for ref, outcome in zip(refs, results):
        if isinstance(outcome, PageExtract):
            pages.append(outcome)
            continue
        log.warning(
            "extract.page_failed",
            extra={"ref": ref.split("/")[-1], "exc_type": type(outcome).__name__},
        )
        pages.append(
            PageExtract(
                ref=ref,
                page=len(pages) + 1,
                confidence=0.0,
                degraded=[{"node": "doc", "code": "page_extract_failed", "layer": "R2", "detail": {"exc_type": type(outcome).__name__}}],
            )
        )
    return pages


__all__ = ["PageExtract", "extract_page", "extract_pages", "harvest_items"]
