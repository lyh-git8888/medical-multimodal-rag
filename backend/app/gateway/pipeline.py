"""网关流水线：进图之前的三件事——质量检测、脱敏、预算初始化。

放在图外有两个理由：
1. 这些都是确定性逻辑，不需要 State 流转，也不需要 LLM；
2. 不合格的图片在**建图任务之前**就退回，能省掉一次完整的图执行与一次人工排期。

一条业务策略需要显式说明：**任一页不合格 → 整单退回重拍**。
多页单据如果糊了一页，缺的那一页不会被标成 `missing`，而是被当作「本来就没有」，
这比少答更危险——所以宁可让用户重拍一次。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path

from app.core.config import get_settings
from app.core.errors import ImageUnreadableError
from app.core.logging import get_logger
from app.core.privacy import mask_text
from app.gateway.quality import QualityReport, assess

log = get_logger("app.gateway.pipeline")


@dataclass
class GatewayReport:
    """网关结论。`accepted=False` 时 `rejected` 非空。"""

    accepted: bool
    question: str = ""
    quality: list[dict[str, object]] = field(default_factory=list)
    rejected: list[dict[str, object]] = field(default_factory=list)
    budget: dict[str, int] = field(default_factory=dict)
    degraded: list[dict[str, object]] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "accepted": self.accepted,
            "quality": self.quality,
            "rejected": self.rejected,
            "degraded": self.degraded,
        }


def _assess_one(ref: str) -> tuple[str, QualityReport | None]:
    """单张检测。文件不存在 / 解码失败都归为不通过，不让异常冒到调用方。"""
    from app.api.routes_documents import resolve_ref

    try:
        path = resolve_ref(ref)
        return ref, assess(path)
    except ImageUnreadableError as exc:
        log.info("gateway.image_unreadable", extra={"ref": ref, "reason": str(exc)})
        return ref, QualityReport(ok=False, reasons=["unreadable"], hint="图片无法解码，请重新拍照或导出")
    except Exception as exc:  # 文件被清理、引用越界等
        log.warning("gateway.image_invalid", extra={"ref": ref, "error": str(exc)})
        return ref, QualityReport(ok=False, reasons=["missing"], hint="文件不存在或引用非法")


async def inspect(image_refs: list[str] | None, question: str = "") -> GatewayReport:
    """跑完网关。CPU 密集的质量检测放线程池，避免阻塞事件循环。"""
    settings = get_settings()
    refs = list(image_refs or [])

    results: list[tuple[str, QualityReport | None]] = []
    if refs:
        results = await asyncio.to_thread(lambda: [_assess_one(ref) for ref in refs])

    quality: list[dict[str, object]] = []
    rejected: list[dict[str, object]] = []
    for ref, report in results:
        if report is None:
            continue
        quality.append({"ref": ref, **report.as_dict()})
        if not report.ok:
            rejected.append({"ref": ref, "reasons": report.reasons, "hint": report.hint})

    # 提问也可能夹带患者信息（用户常把名字抄进问题里），进图前统一脱敏
    masked_question = mask_text(question).text if question else ""

    report = GatewayReport(
        accepted=not rejected,
        question=masked_question,
        quality=quality,
        rejected=rejected,
        budget=settings.budget_defaults,
    )
    log.info(
        "gateway.inspect",
        extra={
            "images": len(refs),
            "rejected": len(rejected),
            "accepted": report.accepted,
        },
    )
    return report


def resolve_all(image_refs: list[str]) -> list[Path]:
    """把引用的单据全部解析成绝对路径；任一非法直接抛错。"""
    from app.api.routes_documents import resolve_ref

    return [resolve_ref(ref) for ref in image_refs]


__all__ = ["GatewayReport", "inspect", "resolve_all"]
