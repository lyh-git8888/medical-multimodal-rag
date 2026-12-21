"""图片质量检测（网关层，确定性逻辑，不消耗任何模型调用）。

四类问题在**进图之前**拦掉，否则代价是：③ 抽取拿到一张糊图 → 全字段 missing →
⑧ 转人工，浪费一次完整的图执行与人工排期。

判定项与阈值都来自配置，可用不同医院的拍摄习惯调：
- 模糊：灰度拉普拉斯方差 < `QUALITY_BLUR_VAR_MIN`
- 过曝 / 欠曝：亮端或暗端像素占比超过 40%
- 过小：最短边 < 480px（再小 OCR 与 VLM 都不可靠）
- 长图：长宽比 > 5（通常是聊天记录截图，需要切段后再送）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from app.core.config import get_settings
from app.core.errors import ImageUnreadableError
from app.core.logging import get_logger

log = get_logger("app.gateway.quality")

# 检测前统一缩放到这个边长以内：只影响速度，不影响方差判定的相对关系
_WORK_SIDE = 1024
# 长宽比超过它视为长截图，需要先切段
_MAX_ASPECT = 5.0
_MIN_SIDE = 480
# 过曝/欠曝不能用「亮像素占比」判：单据本身就是白纸黑字，白底常占 70%~90%。
# 只有当整图几乎没有任何暗部（近全白），或几乎全黑时才算曝光问题。
_BRIGHT_RATIO_MAX = 0.95
_DARK_RATIO_MAX = 0.60
# 暗部占比低于它说明整张图可能没有文字（空白纸 / 严重反光）
_TEXT_RATIO_MIN = 0.001


@dataclass
class QualityReport:
    """质量检测结果。`ok=False` 时 `reasons` 至少有一项。"""

    ok: bool
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    hint: str = ""

    def as_dict(self) -> dict[str, object]:
        return {"ok": self.ok, "reasons": self.reasons, "metrics": self.metrics, "hint": self.hint}


def _load_gray(path: Path) -> tuple[Image.Image, tuple[int, int]]:
    """返回（缩放后的灰度图, 原始尺寸）。

    原始尺寸必须单独保留：分辨率判定要看原图，
    缩放后的尺寸会被 thumbnail 压到 1024 以内，判断会失真。
    """
    try:
        with Image.open(path) as img:
            original = img.size
            gray = img.convert("L")
            gray.thumbnail((_WORK_SIDE, _WORK_SIDE))
            return gray.copy(), original
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageUnreadableError(f"图片无法解码：{path.name}") from exc


def _laplacian_var(gray: np.ndarray) -> float:
    """四邻域拉普拉斯响应的方差：越小越糊。"""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    center = gray[1:-1, 1:-1]
    lap = (
        -4.0 * center
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(lap.var())


def assess(path: str | Path) -> QualityReport:
    """检测单张图片。抛 `ImageUnreadableError` 表示文件本身坏了。"""
    settings = get_settings()
    file_path = Path(path)
    image, original = _load_gray(file_path)
    pixels = np.asarray(image, dtype=np.float32)
    total = pixels.size or 1

    width, height = original
    metrics = {
        "width": float(width),
        "height": float(height),
        "blur_var": round(_laplacian_var(pixels), 2),
        "bright_ratio": round(float((pixels > settings.quality_expo_high).sum()) / total, 4),
        "dark_ratio": round(float((pixels < settings.quality_expo_low).sum()) / total, 4),
        "aspect": round(max(width, height) / max(1, min(width, height)), 2),
    }

    reasons: list[str] = []
    hints: list[str] = []

    if metrics["blur_var"] < settings.quality_blur_var_min:
        reasons.append("blurry")
        hints.append("照片模糊，请对焦后重拍")
    if metrics["bright_ratio"] > _BRIGHT_RATIO_MAX:
        reasons.append("too_bright")
        hints.append("存在反光或过曝，请避开强光重拍")
    if metrics["dark_ratio"] > _DARK_RATIO_MAX:
        reasons.append("too_dark")
        hints.append("光线过暗，请在明亮处重拍")
    if (metrics["dark_ratio"] < _TEXT_RATIO_MIN
            and "too_bright" not in reasons
            and metrics["aspect"] <= _MAX_ASPECT):
        reasons.append("no_text")
        hints.append("未检测到文字笔画，请确认拍到了单内容")
    if min(width, height) < _MIN_SIDE:
        reasons.append("too_small")
        hints.append(f"分辨率过低（{width}×{height}），请拍清晰一些")
    if metrics["aspect"] > _MAX_ASPECT:
        reasons.append("too_long")
        hints.append("长截图建议分段上传，或用原图重拍")

    report = QualityReport(
        ok=not reasons,
        reasons=reasons,
        metrics=metrics,
        hint="；".join(hints),
    )
    log.info("gateway.quality", extra={"file": file_path.name, "ok": report.ok,
                                       "reasons": reasons, **metrics})
    return report


def assess_many(paths: list[str | Path]) -> tuple[list[QualityReport], list[Path]]:
    """批量检测，返回（全部报告, 不合格文件列表）。单张坏图不打断其余。"""
    reports: list[QualityReport] = []
    rejected: list[Path] = []
    for item in paths:
        try:
            report = assess(item)
        except ImageUnreadableError:
            rejected.append(Path(item))
            reports.append(QualityReport(ok=False, reasons=["unreadable"], hint="图片无法解码"))
            continue
        reports.append(report)
        if not report.ok:
            rejected.append(Path(item))
    return reports, rejected


__all__ = ["QualityReport", "assess", "assess_many"]
