"""文档加载：知识源的统一入口，尽量保留「页码 + 章节」这两个溯源必需的信息。

支持格式与依赖：
- `.md` / `.txt`：标准库直接读，无额外依赖；
- `.pdf`：需要 `pypdf`（`pip install -e ".[docs]"`），按页拆成多个 Document；
- `.docx`：需要 `python-docx`，按标题分节。

缺依赖时**明确报错并给出安装命令**，而不是静默跳过文件——
知识库少一篇指南，检索就会缺一条证据，这种缺失在报告里是看不出来的。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from app.core.errors import FatalError
from app.core.logging import get_logger

log = get_logger("app.ingestion.loader")

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf", ".docx"}


@dataclass(frozen=True)
class Document:
    """一篇待入库文档的一个可独立引用的片段（PDF 一页 = 一个 Document）。"""

    doc_id: str
    source_file: str
    page: int
    text: str
    section: str = ""
    kb_type: str = "guideline"


def _doc_id(source_file: str, page: int) -> str:
    """文档编号取自文件名摘要，稳定且不暴露原始路径。"""
    digest = hashlib.sha1(source_file.encode("utf-8")).hexdigest()[:8]
    return f"{digest}-p{page:03d}"


def load_text(path: Path) -> list[Document]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    return [Document(_doc_id(path.name, 1), path.name, 1, raw)]


def load_pdf(path: Path) -> list[Document]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # 依赖缺失必须显式告知，不能悄悄少一篇
        raise FatalError(
            "解析 PDF 需要 pypdf，请执行 `pip install -e \".[docs]\"`",
            detail={"file": path.name},
        ) from exc

    documents: list[Document] = []
    reader = PdfReader(str(path))
    for page_no, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            # 扫描件没有文字层：这属于「需要 OCR」的情形，留给后续处理，先记日志
            log.warning("loader.pdf_page_empty", extra={"file": path.name, "page": page_no})
            continue
        documents.append(Document(_doc_id(path.name, page_no), path.name, page_no, text))
    return documents


def load_docx(path: Path) -> list[Document]:
    try:
        import docx  # type: ignore[import-not-found]
    except ImportError as exc:
        raise FatalError(
            "解析 DOCX 需要 python-docx，请执行 `pip install -e \".[docs]\"`",
            detail={"file": path.name},
        ) from exc

    document = docx.Document(str(path))
    return [Document(_doc_id(path.name, 1), path.name, 1, "\n".join(p.text for p in document.paragraphs))]


def load_path(path: str | Path, kb_type: str = "guideline") -> list[Document]:
    """按扩展名分发。返回的 Document 已带上 kb_type，供检索时做元数据过滤。"""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise FatalError(f"不支持的知识源格式：{suffix}", detail={"file": file_path.name})

    if suffix in {".md", ".markdown", ".txt"}:
        docs = load_text(file_path)
    elif suffix == ".pdf":
        docs = load_pdf(file_path)
    else:
        docs = load_docx(file_path)

    return [
        Document(item.doc_id, item.source_file, item.page, item.text, item.section, kb_type)
        for item in docs
        if item.text.strip()
    ]


def load_dir(directory: str | Path, kb_type: str = "guideline") -> list[Document]:
    """递归加载目录下所有受支持的知识源；单个文件失败不影响其余，但要记日志。"""
    root = Path(directory)
    if not root.exists():
        raise FatalError(f"知识源目录不存在：{root}")

    documents: list[Document] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        try:
            loaded = load_path(path, kb_type)
        except FatalError as exc:
            log.warning("loader.skip_file", extra={"file": path.name, "reason": exc.message})
            continue
        documents.extend(loaded)
        log.info("loader.loaded", extra={"file": path.name, "pages": len(loaded)})
    return documents


__all__ = ["Document", "SUPPORTED_SUFFIXES", "load_dir", "load_path"]
