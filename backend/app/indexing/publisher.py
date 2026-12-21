"""索引发布：把分块结果落成一个**可回滚的版本目录**。

版本化不是为了好看：`Evidence.index_version` 会跟着每条证据进报告，
如果索引被原地覆盖，历史报告里的"第 12 页"就可能指向另一份内容，引用直接失效。

发布流程（原子）：
    写 `.tmp-<version>/` → 全部落盘 → `rename` 成 `<version>/` → 更新 `active.json` → 清理旧版
`rename` 在同一文件系统内是原子的，因此检索侧永远不会读到"写了一半"的索引。
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from app.core.config import get_settings
from app.core.errors import FatalError
from app.core.logging import get_logger
from app.indexing.bm25_index import BM25Store
from app.indexing.chunker import Chunk, index_text
from app.indexing.embedder import Embedder, get_embedder
from app.indexing.vector_store import LocalVectorStore

log = get_logger("app.indexing.publisher")

CHUNKS_FILE = "chunks.jsonl"
MANIFEST_FILE = "manifest.json"
ACTIVE_FILE = "active.json"
KEEP_VERSIONS = 3


@dataclass
class PublishReport:
    version: str
    path: str
    chunks: int
    docs: int
    dim: int
    embed_model: str
    pruned: list[str] = field(default_factory=list)


def load_chunks(directory: Path) -> list[dict[str, object]]:
    """读回分块元数据。缺文件说明索引不完整，直接报错而不是返回空列表。"""
    path = directory / CHUNKS_FILE
    if not path.exists():
        raise FatalError("索引缺少 chunks.jsonl，请重新构建", detail={"dir": str(directory)})
    items: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    return items


def _next_version(index_dir: Path) -> str:
    """版本号 = UTC 时间戳；同秒重复时加序号，保证目录唯一。"""
    base = datetime.now(timezone.utc).strftime("v%Y%m%d%H%M%S")
    candidate = base
    suffix = 1
    while (index_dir / candidate).exists():
        suffix += 1
        candidate = f"{base}-{suffix}"
    return candidate


def _prune(index_dir: Path, keep: int = KEEP_VERSIONS) -> list[str]:
    """只保留最近 N 个版本；`active` 指向的版本无论多旧都不删。"""
    versions = sorted(
        (item for item in index_dir.iterdir()
         if item.is_dir() and item.name.startswith("v") and not item.name.startswith(".tmp")),
        key=lambda item: item.name,
        reverse=True,
    )
    active = _read_active(index_dir)
    removed: list[str] = []
    for item in versions[keep:]:
        if item.name == active:
            continue
        shutil.rmtree(item, ignore_errors=True)
        removed.append(item.name)
    return removed


def _read_active(index_dir: Path) -> str:
    path = index_dir / ACTIVE_FILE
    if not path.exists():
        return ""
    try:
        return str(json.loads(path.read_text(encoding="utf-8")).get("version", ""))
    except (json.JSONDecodeError, OSError):
        return ""


def active_version(index_dir: Path | None = None) -> str:
    """当前生效版本：优先 active.json，其次配置里的 INDEX_VERSION。"""
    directory = index_dir or get_settings().vector_index_dir
    version = _read_active(directory)
    if version and (directory / version).exists():
        return version
    return get_settings().index_version


def publish(
    chunks: list[Chunk],
    version: str | None = None,
    embedder: Embedder | None = None,
    index_dir: Path | None = None,
) -> PublishReport:
    """构建并发布一个新版本。调用方负责传「已分块」的结果。"""
    if not chunks:
        raise FatalError("索引内容为空，拒绝发布（空索引会让检索永远返回空）")

    settings = get_settings()
    directory = index_dir or settings.vector_index_dir
    directory.mkdir(parents=True, exist_ok=True)
    embedder = embedder or get_embedder()

    version = version or _next_version(directory)
    staging = directory / f".tmp-{version}"
    final = directory / version
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)

    ids = [chunk.chunk_id for chunk in chunks]
    try:
        texts = [index_text(chunk) for chunk in chunks]
        vectors = embedder.embed(texts)
        LocalVectorStore(ids, vectors).save(staging)
        BM25Store.build([(chunk.chunk_id, text) for chunk, text in zip(chunks, texts)]).save(staging)

        with (staging / CHUNKS_FILE).open("w", encoding="utf-8") as handle:
            for chunk in chunks:
                handle.write(json.dumps(chunk.__dict__, ensure_ascii=False) + "\n")

        manifest = {
            "version": version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "chunks": len(chunks),
            "docs": len({chunk.doc_id for chunk in chunks}),
            "dim": int(vectors.shape[1]),
            "embed_model": embedder.model_id,
            "sources": sorted({chunk.source_file for chunk in chunks}),
        }
        (staging / MANIFEST_FILE).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        staging.rename(final)
    except Exception:
        # 失败必须清掉半成品，否则下次 _next_version 会撞名
        shutil.rmtree(staging, ignore_errors=True)
        raise

    (directory / ACTIVE_FILE).write_text(
        json.dumps({"version": version}, ensure_ascii=False), encoding="utf-8"
    )
    pruned = _prune(directory)

    log.info(
        "publisher.published",
        extra={"version": version, "chunks": len(chunks), "dim": int(vectors.shape[1]), "pruned": pruned},
    )
    return PublishReport(
        version=version,
        path=str(final),
        chunks=len(chunks),
        docs=manifest["docs"],
        dim=int(vectors.shape[1]),
        embed_model=embedder.model_id,
        pruned=pruned,
    )


__all__ = ["PublishReport", "active_version", "load_chunks", "publish"]
