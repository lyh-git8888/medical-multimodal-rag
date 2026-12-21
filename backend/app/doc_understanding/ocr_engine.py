"""OCR 兜底：VLM 读不出（低置信）时补一层文字。

定位很明确——**不是主链路**。VLM 直接看懂整页版式，OCR 只提供字面，
所以这里只产出「文本 + 行级置信」，把结构留给 `extractor` 从文本里再抽一遍。

PaddleOCR 是重依赖（paddlepaddle 数百 MB），所以：
- 懒加载：第一次真正用到才 import，不影响启动；
- 缺失不抛异常：返回 `OcrResult(available=False)`，由调用方记 R2 降级；
- 语言/置信阈值走配置，不在这里硬编码。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from app.core.config import get_settings
from app.core.errors import OCRShardFailedError
from app.core.logging import get_logger

log = get_logger("app.doc_understanding.ocr_engine")

_ENGINE = None
_ENGINE_FAILED = False


@dataclass
class OcrLine:
    text: str
    conf: float
    box: list[list[float]] = field(default_factory=list)


@dataclass
class OcrResult:
    """`available=False` 表示环境里没有 OCR，不是这一页读失败。"""

    text: str
    lines: list[OcrLine] = field(default_factory=list)
    mean_conf: float = 0.0
    available: bool = True

    @property
    def ok(self) -> bool:
        return self.available and bool(self.text.strip())


def _get_engine():
    """懒加载 PaddleOCR。失败只记一次，后续调用直接返回 None（避免反复重试拖慢请求）。"""
    global _ENGINE, _ENGINE_FAILED
    if _ENGINE is not None or _ENGINE_FAILED:
        return _ENGINE

    settings = get_settings()
    try:
        from paddleocr import PaddleOCR  # type: ignore[import-not-found]
    except ImportError:
        _ENGINE_FAILED = True
        log.warning("ocr.unavailable", extra={"hint": 'pip install -e ".[ocr]"'})
        return None

    try:
        # use_angle_cls：单据常有竖排小标题，方向分类能救回一部分
        _ENGINE = PaddleOCR(use_angle_cls=True, lang=settings.ocr_lang, show_log=False)
    except Exception as exc:  # 模型下载失败、显存不足等
        _ENGINE_FAILED = True
        log.warning("ocr.init_failed", extra={"exc_type": type(exc).__name__})
        return None
    return _ENGINE


def _run_ocr(array) -> OcrResult:
    """真正跑一次识别。返回值保留行级置信，均值只作参考（长空白行会把它拉低）。"""
    settings = get_settings()
    engine = _get_engine()
    if engine is None:
        return OcrResult(text="", available=False)

    try:
        raw = engine.ocr(array)
    except Exception as exc:
        raise OCRShardFailedError("OCR 识别失败", detail={"exc_type": type(exc).__name__}) from exc

    lines: list[OcrLine] = []
    # PaddleOCR 3.x 返回结构是 [{"rec_texts": [...], "rec_scores": [...]}]，
    # 2.x 是 [[[box, (text, score)], ...]]，两种都兼容，避免锁死版本。
    for page in raw or []:
        if isinstance(page, dict):
            for text, score in zip(page.get("rec_texts") or [], page.get("rec_scores") or []):
                lines.append(OcrLine(text=str(text), conf=float(score)))
            continue
        for entry in page or []:
            try:
                box, (text, score) = entry
            except (TypeError, ValueError):
                continue
            conf = float(score)
            if conf < settings.ocr_min_conf:
                continue  # 低置信碎片进文本只会污染后续抽取
            lines.append(OcrLine(text=str(text), conf=conf, box=box))

    text = "\n".join(line.text for line in lines)
    mean_conf = round(sum(line.conf for line in lines) / len(lines), 3) if lines else 0.0
    return OcrResult(text=text, lines=lines, mean_conf=mean_conf)


async def ocr_image(prepared) -> OcrResult:
    """对 `Prepared` 跑 OCR。放线程池：Paddle 推理是同步阻塞的。"""
    settings = get_settings()
    if not settings.ocr_enabled:
        return OcrResult(text="", available=False)
    if _get_engine() is None:
        return OcrResult(text="", available=False)

    result = await asyncio.to_thread(_run_ocr, prepared.to_ocr_array())
    if result.available:
        log.info("ocr.done", extra={"file": prepared.source.name, "lines": len(result.lines), "conf": result.mean_conf})
    return result


def reset_engine() -> None:
    """测试用：清掉缓存的引擎与失败标记。"""
    global _ENGINE, _ENGINE_FAILED
    _ENGINE = None
    _ENGINE_FAILED = False


__all__ = ["OcrLine", "OcrResult", "ocr_image", "reset_engine"]
