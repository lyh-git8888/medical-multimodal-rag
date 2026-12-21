"""图片预处理：把手机随手拍的单据整理成模型能读的样子。

只做四件确定性的事，顺序有讲究：

1. **EXIF 转正**：手机竖拍的照片在磁盘上是横躺的，不转正 VLM/OCR 会读到侧倒文字；
2. **缩放**：长边压到 1600px。检验单字号小，降到 800 会丢小数点和箭头，
   但原图 4000px 又纯属浪费 token 与显存——1600 是实测可读与成本的分界；
3. **灰度 + 自动对比度**：扫描件偏灰、拍照反光时，二值化前先拉开对比度；
4. **不做二值化**：VLM 读彩色原图效果更好，二值化只对 OCR 有用，
   所以二值化放在 `to_ocr_array()` 里按需生成，不影响送给 VLM 的那份。

任何一步失败都抛 `ImageUnreadableError`——成因在网关通常已拦掉，
走到这里还失败说明文件被破坏，属于 R3，重试无意义。
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.errors import ImageUnreadableError
from app.core.logging import get_logger

log = get_logger("app.doc_understanding.preprocess")

# Pillow 10 的常量位置；用新名字避免旧别名在新版被删
_RESAMPLE = Image.Resampling.LANCZOS

# 长边上限：见模块注释
MAX_EDGE = 1600
# 低于这个尺寸的图先放大，否则 OCR 认不出形成"读得到但读不清"
MIN_EDGE = 640


@dataclass
class Prepared:
    """预处理结果。原图路径保留，便于报错时定位到具体文件。"""

    image: Image.Image
    source: Path
    width: int
    height: int
    rotated: bool = False
    resized: bool = False
    grayscale: bool = False

    def png_bytes(self) -> bytes:
        """送给 VLM 的字节流。统一 PNG：JPEG 二次压缩会糊掉小字号。"""
        buffer = io.BytesIO()
        self.image.save(buffer, format="PNG", optimize=True)
        return buffer.getvalue()

    def to_ocr_array(self):
        """OCR 用图：灰度 + 自动对比度 + 二值化。

        `point` 二值化比 Otsu 粗糙一些，但对"白纸黑字"的单据足够，
        且不需要 numpy 之外的依赖；拍歪/阴影重的图本来就是网关该退的。
        """
        import numpy as np

        gray = ImageOps.autocontrast(self.image.convert("L"), cutoff=2)
        return np.asarray(gray.point(lambda px: 255 if px > 160 else 0))


def preprocess(path: Path | str) -> Prepared:
    """同步实现：调用方负责丢进线程池（PIL 解码是 CPU 密集）。"""
    source = Path(path)
    try:
        with Image.open(source) as raw:
            # ① EXIF 转正：必须先做，后续所有坐标才可信
            transpose = ImageOps.exif_transpose(raw)
            rotated = transpose is not raw and transpose.size != raw.size
            image = transpose.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageUnreadableError("图片无法解码", detail={"file": source.name}) from exc

    width, height = image.size
    if width <= 0 or height <= 0:
        raise ImageUnreadableError("图片尺寸非法", detail={"file": source.name})

    # ② 缩放：只缩不放，避免把小图放大成糊图
    long_edge = max(width, height)
    resized = False
    if long_edge > MAX_EDGE:
        ratio = MAX_EDGE / long_edge
        image = image.resize((max(1, round(width * ratio)), max(1, round(height * ratio))), _RESAMPLE)
        resized = True
    elif long_edge < MIN_EDGE:
        ratio = MIN_EDGE / long_edge
        image = image.resize((round(width * ratio), round(height * ratio)), _RESAMPLE)
        resized = True

    # ③ 自动对比度：反光、偏灰的扫描件能救回来一点；正常图几乎无损
    image = ImageOps.autocontrast(image, cutoff=1)

    prepared = Prepared(
        image=image,
        source=source,
        width=image.size[0],
        height=image.size[1],
        rotated=rotated,
        resized=resized,
    )
    if rotated or resized:
        log.info(
            "preprocess.adjusted",
            extra={
                "file": source.name,
                "from": [width, height],
                "to": [prepared.width, prepared.height],
                "rotated": rotated,
            },
        )
    return prepared


__all__ = ["MAX_EDGE", "MIN_EDGE", "Prepared", "preprocess"]
