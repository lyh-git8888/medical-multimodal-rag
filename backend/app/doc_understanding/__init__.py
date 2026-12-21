"""图文理解（M3）对外只暴露一个入口：`understand()`。

调用方（③ 图文理解节点）不该知道里面有 VLM、OCR、预处理几个环节，
否则换模型就要改图节点。这里把「多页 → 一页一页读 → 合并 → 校验」收成一个结果对象，
节点只做两件事：把 `missing` / `degraded` 转进 State，然后决定是否重分诊。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.core.config import get_settings
from app.core.errors import ImageUnreadableError
from app.core.logging import get_logger
from app.doc_understanding.extractor import PageExtract, extract_pages
from app.doc_understanding.merger import merge_pages
from app.doc_understanding.schema_validator import validate

log = get_logger("app.doc_understanding")


@dataclass
class UnderstandResult:
    payload: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    hit_rate: float = 0.0
    missing: list[str] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    degraded: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    ocr_used: bool = False
    pages: int = 0
    ok_pages: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "payload": self.payload,
            "confidence": self.confidence,
            "hit_rate": self.hit_rate,
            "missing": self.missing,
            "conflicts": self.conflicts,
            "degraded": self.degraded,
            "warnings": self.warnings,
            "ocr_used": self.ocr_used,
            "pages": self.pages,
            "ok_pages": self.ok_pages,
        }


async def understand(image_refs: list[str], doc_type: str = "unknown") -> UnderstandResult:
    """读完整单。全部页都读不出才抛 `ImageUnreadableError`（R3）。

    单页失败 → 记 `degraded` 继续，但**必须**在 `missing` 里留痕：
    少读一页和"这页本来没有"在报告里看起来一样，这个区别必须被记下来。
    """
    settings = get_settings()
    refs = [ref for ref in (image_refs or []) if ref]
    if not refs:
        raise ImageUnreadableError("未提供图片")

    pages: list[PageExtract] = await extract_pages(refs, doc_type)

    readable = [page for page in pages if page.ok]
    if not readable:
        # 一页都读不出来：重试同一批图没有意义，直接 R3
        first_error = next(
            (item for page in pages for item in page.degraded if item.get("code") == "page_extract_failed"),
            None,
        )
        raise ImageUnreadableError("全部图片均无法识别", detail={"pages": len(refs), "first": str(first_error)[:120]})

    merged = merge_pages([(page.page, page.payload) for page in readable])
    validation = validate(merged.merged, doc_type)

    degraded: list[dict[str, Any]] = [item for page in pages for item in page.degraded]
    if len(readable) < len(refs):
        degraded.append(
            {
                "node": "doc",
                "code": "page_extract_failed",
                "layer": "R2",
                "detail": {"failed_pages": len(refs) - len(readable), "total_pages": len(refs)},
            }
        )

    confidence = round(sum(page.confidence for page in readable) / len(readable), 3)
    missing = list(validation.missing)

    if merged.conflicts:
        # 冲突不在这里裁决：⑧ 要结合检索证据判断哪一页可信
        missing.append("extract:conflict_review")
    if confidence < settings.ocr_min_conf:
        missing.append("extract:low_confidence")

    result = UnderstandResult(
        payload=validation.normalized,
        confidence=confidence,
        hit_rate=validation.hit_rate,
        missing=missing,
        conflicts=merged.conflicts,
        degraded=degraded,
        warnings=validation.warnings,
        ocr_used=any(page.ocr_used for page in pages),
        pages=len(refs),
        ok_pages=len(readable),
    )

    log.info(
        "understand.done",
        extra={
            "doc_type": doc_type,
            "pages": result.pages,
            "ok_pages": result.ok_pages,
            "confidence": confidence,
            "hit_rate": result.hit_rate,
            "conflicts": len(result.conflicts),
            "ocr_used": result.ocr_used,
        },
    )
    return result


__all__ = ["UnderstandResult", "understand"]
