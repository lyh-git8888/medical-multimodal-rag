"""单据上传：把图片落盘并返回可给 `/analysis` 用的引用。

安全要点（上传接口是攻击面最集中的地方）：
1. **文件名不可信**：只取 basename、白名单字符、限长，落盘时用 uuid 重命名；
2. **内容不可信**：不只看扩展名与 Content-Type，还校验文件头魔数；
3. **体积可控**：单文件上限 + 单次张数上限，逐块写入并实时累加，超限立即中止；
4. **不覆盖**：目录按 trace_id 隔离，文件名带序号与哈希前缀。
"""

from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, UploadFile
from pydantic import BaseModel, Field

from app.api.deps import TraceIdDep, UserDep, rate_limit
from app.core.config import get_settings
from app.core.errors import FatalError, QualityRejectedError
from app.core.logging import get_logger

router = APIRouter(prefix="/documents", tags=["单据"])
log = get_logger("app.api.documents")

# 魔数白名单：只收图片，PDF 与 DICOM 后续单独开口子（解析链不同）
_MAGIC: dict[str, tuple[bytes, ...]] = {
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".webp": (b"RIFF",),
}
_SAFE_NAME = re.compile(r"[^\w.\-]+", re.UNICODE)


class UploadedFile(BaseModel):
    ref: str = Field(..., description="传给 /analysis 的 image_refs")
    name: str = Field(..., description="原始文件名（已清洗）")
    size: int
    sha256: str


class UploadResponse(BaseModel):
    trace_id: str
    files: list[UploadedFile] = Field(default_factory=list)


def _safe_name(raw: str) -> str:
    """只保留主文件名与安全字符；空名给默认值。"""
    base = Path(raw or "").name
    cleaned = _SAFE_NAME.sub("_", base).strip("._")[:80]
    return cleaned or "upload.png"


def _check_magic(head: bytes, suffix: str) -> None:
    expected = _MAGIC.get(suffix)
    if expected is None:
        raise QualityRejectedError(f"不支持的文件类型：{suffix or '未知'}")
    if not any(head.startswith(sig) for sig in expected):
        raise QualityRejectedError("文件内容与扩展名不符，请上传真实的图片文件")


@router.post("", response_model=UploadResponse, dependencies=[Depends(rate_limit)],
             summary="上传单据图片")
async def upload_documents(
    user: UserDep,
    trace_id: TraceIdDep,
    files: Annotated[list[UploadFile], File(description="单据图片，支持多张")],
) -> UploadResponse:
    settings = get_settings()
    if not files:
        raise QualityRejectedError("没有收到任何文件")
    if len(files) > settings.upload_max_files:
        raise QualityRejectedError(f"单次最多上传 {settings.upload_max_files} 张")

    max_bytes = settings.upload_max_mb * 1024 * 1024
    target_dir = settings.upload_dir / trace_id
    target_dir.mkdir(parents=True, exist_ok=True)

    saved: list[UploadedFile] = []
    for index, upload in enumerate(files):
        raw_name = _safe_name(upload.filename or "")
        suffix = Path(raw_name).suffix.lower()
        head = await upload.read(16)          # 只读前 16 字节判魔数
        _check_magic(head, suffix)

        digest = hashlib.sha256(head)
        written = len(head)
        # 保留原始名片段：既有助排查，也让 ③ 的 stub 能按文件名约定工作
        stored_name = f"{index:02d}_{uuid.uuid4().hex[:8]}_{raw_name}"
        path = target_dir / stored_name

        with path.open("wb") as sink:
            sink.write(head)
            while chunk := await upload.read(64 * 1024):
                written += len(chunk)
                if written > max_bytes:
                    sink.close()
                    path.unlink(missing_ok=True)
                    raise QualityRejectedError(
                        f"{raw_name} 超过单文件上限 {settings.upload_max_mb} MB"
                    )
                digest.update(chunk)
                sink.write(chunk)

        if written == 0:
            path.unlink(missing_ok=True)
            raise QualityRejectedError(f"{raw_name} 是空文件")

        saved.append(
            UploadedFile(
                ref=f"{trace_id}/{stored_name}",   # 相对 upload_dir，避免暴露绝对路径
                name=raw_name,
                size=written,
                sha256=digest.hexdigest(),
            )
        )

    log.info(
        "documents.uploaded",
        extra={"count": len(saved), "bytes": sum(f.size for f in saved), "role": user.role.value},
    )
    return UploadResponse(trace_id=trace_id, files=saved)


def resolve_ref(ref: str) -> Path:
    """把 `trace_id/文件名` 解析成绝对路径，并确保不越出上传目录。"""
    settings = get_settings()
    root = settings.upload_dir.resolve()
    candidate = (root / ref).resolve()
    # 关键防护：`..` 或绝对路径拼接后必须仍在 root 之下
    if root not in candidate.parents and candidate != root:
        raise QualityRejectedError("非法的文件引用")
    if not candidate.is_file():
        raise FatalError("文件不存在或已被清理")
    return candidate


@router.get("/{ref:path}/meta", summary="查文件元信息")
async def file_meta(
    ref: str,
    _user: UserDep,
    ) -> dict[str, Any]:
    path = resolve_ref(ref)
    stat = path.stat()
    return {
        "ref": ref,
        "name": path.name,
        "size": stat.st_size,
        "exists": True,
    }


__all__ = ["router", "resolve_ref"]
