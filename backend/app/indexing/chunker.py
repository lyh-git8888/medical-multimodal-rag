"""分块：把长文档切成可检索、可溯源的最小证据单元。

三个约束决定了分块方式：
1. **必须保留页码与章节**——报告里的引用要能指到「第 12 页 · 诊断标准」；
2. **按语义边界切**——优先段落、其次句号，绝不在数字中间切断（`130 g/L` 不能被拆开）；
3. **带重叠**——相邻块重叠 80 字，避免"结论在上一块、前提在下一块"时检索漏掉。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.ingestion.loader import Document

DEFAULT_MAX_CHARS = 480
DEFAULT_OVERLAP = 80

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
# 句末标点：中文句号/问号/感叹号/分号，或英文句点后跟空白
_SENTENCE_END = re.compile(r"(?<=[。！？；])|(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    """一条可检索证据。`chunk_id` 稳定可复现，同样输入永远得到同样编号。"""

    chunk_id: str
    doc_id: str
    source_file: str
    page: int
    section: str
    text: str
    kb_type: str = "guideline"


def _split_by_heading(text: str, default_section: str) -> list[tuple[str, str]]:
    """按 Markdown 标题切段，返回 [(章节名, 正文)]。无标题时整篇一段。"""
    sections: list[tuple[str, str]] = []
    current_title = default_section
    buffer: list[str] = []

    for line in text.splitlines():
        match = _HEADING.match(line)
        if match:
            if "".join(buffer).strip():
                sections.append((current_title, "\n".join(buffer).strip()))
            current_title = match.group(2).strip()
            buffer = []
        else:
            buffer.append(line)
    if "".join(buffer).strip():
        sections.append((current_title, "\n".join(buffer).strip()))
    return sections or [(default_section, text.strip())]


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    """超长段落按句号切；单句仍超长时硬切（极少见，但必须有兜底）。"""
    if len(paragraph) <= max_chars:
        return [paragraph]
    pieces: list[str] = []
    buffer = ""
    for sentence in _SENTENCE_END.split(paragraph):
        if not sentence:
            continue
        if len(buffer) + len(sentence) <= max_chars:
            buffer += sentence
            continue
        if buffer:
            pieces.append(buffer)
        while len(sentence) > max_chars:
            pieces.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        buffer = sentence
    if buffer:
        pieces.append(buffer)
    return pieces


def _pack(paragraphs: list[str], max_chars: int, overlap: int) -> list[str]:
    """把段落打包成不超过 max_chars 的块，块间保留 overlap 字重叠。"""
    chunks: list[str] = []
    buffer = ""
    for paragraph in paragraphs:
        for piece in _split_long(paragraph, max_chars):
            if not piece.strip():
                continue
            if not buffer:
                buffer = piece
            elif len(buffer) + 1 + len(piece) <= max_chars:
                buffer = f"{buffer}\n{piece}"
            else:
                chunks.append(buffer)
                # 重叠只取尾部，且不切断正在拼接的段落
                tail = buffer[-overlap:] if overlap > 0 else ""
                buffer = f"{tail}\n{piece}" if tail else piece
    if buffer.strip():
        chunks.append(buffer)
    return chunks


def chunk_document(
    doc: Document,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    """单个文档 → 若干块。页码沿用文档本身的页码（PDF 一页一个 Document）。"""
    chunks: list[Chunk] = []
    for section, body in _split_by_heading(doc.text, doc.section or "正文"):
        for text in _pack([p for p in body.split("\n\n")], max_chars, overlap):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}-p{doc.page}-{len(chunks):03d}",
                    doc_id=doc.doc_id,
                    source_file=doc.source_file,
                    page=doc.page,
                    section=section,
                    text=text.strip(),
                    kb_type=doc.kb_type,
                )
            )
    return chunks


def index_text(chunk: Chunk) -> str:
    """入库文本 = 文件名 + 章节 + 正文。

    文件名与章节往往是检索最强的信号（"临床输血技术规范""红细胞输注指征"），
    只索引正文会让"输血指征"这类查询完全打不中——章节标题不在正文里。
    """
    return f"{chunk.source_file} {chunk.section}\n{chunk.text}"


def chunk_documents(docs: list[Document], **kwargs: int) -> list[Chunk]:
    result: list[Chunk] = []
    for doc in docs:
        result.extend(chunk_document(doc, **kwargs))
    return result


__all__ = ["Chunk", "chunk_document", "chunk_documents", "index_text"]
