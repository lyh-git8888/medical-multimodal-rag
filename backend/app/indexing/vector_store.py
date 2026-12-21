"""向量库：一个极薄的抽象，目的是让上层（Retriever）不关心底层是 numpy 还是 pgvector。

`local` 实现把向量存成 `.npz`，检索是暴力点积——
在几万条 chunk 的量级下（本项目指南+说明书约 2~5 万块）单次查询 1~3 ms，
比引入 faiss 的运维成本更划算；数据量涨到十万级再换 faiss / pgvector，接口不变。

`pgvector` 实现未完成，选择了**显式报错**而不是静默回落 local：
两套后端的数据会不一致，静默回落会让人误以为检索的是数据库里的最新索引。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from app.core.config import get_settings
from app.core.errors import FatalError
from app.core.logging import get_logger

log = get_logger("app.indexing.vector_store")

VECTORS_FILE = "vectors.npz"
# 只存 id 顺序；完整元数据（正文、页码、章节）由 publisher 写 chunks.jsonl
IDS_FILE = "ids.json"


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    score: float


class VectorStoreLike(Protocol):
    dim: int

    def search(self, vector: np.ndarray, top_k: int, allowed: set[str] | None = None) -> list[SearchHit]: ...

    def size(self) -> int: ...


class LocalVectorStore:
    """内存中的向量矩阵 + 归一化点积。持久化为 `vectors.npz` + `chunks.jsonl`。"""

    def __init__(self, ids: list[str], vectors: np.ndarray) -> None:
        if len(ids) != vectors.shape[0]:
            raise FatalError("向量库条目数与向量行数不一致", detail={"ids": len(ids), "rows": vectors.shape[0]})
        self._ids = ids
        self._vectors = vectors.astype(np.float32)
        self.dim = int(vectors.shape[1]) if vectors.size else 0

    def size(self) -> int:
        return len(self._ids)

    def search(self, vector: np.ndarray, top_k: int, allowed: set[str] | None = None) -> list[SearchHit]:
        if not self._ids or self.dim == 0:
            return []
        query = vector.astype(np.float32).reshape(-1)
        if query.shape[0] != self.dim:
            # 维度不符几乎一定是 embedder 换了模型，报错比返回错结果安全
            raise FatalError(
                "查询向量维度与索引不一致，请重建索引",
                detail={"query_dim": int(query.shape[0]), "index_dim": self.dim},
            )
        scores = self._vectors @ query
        if allowed is not None:
            mask = np.array([cid in allowed for cid in self._ids])
            scores = np.where(mask, scores, -np.inf)
        take = min(top_k, len(scores))
        top_index = np.argpartition(-scores, take - 1)[:take]
        top_index = top_index[np.argsort(-scores[top_index])]
        return [
            SearchHit(self._ids[int(i)], float(scores[i]))
            for i in top_index
            if np.isfinite(scores[i])
        ]

    # ---------------- 持久化 ----------------
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / VECTORS_FILE, vectors=self._vectors)
        (directory / IDS_FILE).write_text(
            json.dumps(self._ids, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> "LocalVectorStore":
        vectors_path = directory / VECTORS_FILE
        ids_path = directory / IDS_FILE
        if not vectors_path.exists() or not ids_path.exists():
            raise FatalError("向量索引文件缺失，请先运行 scripts/build_index.py", detail={"dir": str(directory)})
        vectors = np.load(vectors_path)["vectors"].astype(np.float32)
        ids = json.loads(ids_path.read_text(encoding="utf-8"))
        return cls(ids, vectors)


class PgVectorStore:
    """占位实现：接口已定，接入时只需补 psycopg 与 SQL。"""

    def __init__(self) -> None:
        raise FatalError(
            "pgvector 后端尚未实现，请将 VECTOR_BACKEND 设为 local",
            detail={"backend": "pgvector"},
        )

    def size(self) -> int:
        return 0


def get_vector_store() -> VectorStoreLike:
    settings = get_settings()
    if settings.vector_backend == "pgvector":
        return PgVectorStore()
    return LocalVectorStore.load(settings.index_path)


__all__ = ["LocalVectorStore", "PgVectorStore", "SearchHit", "VectorStoreLike", "get_vector_store"]
