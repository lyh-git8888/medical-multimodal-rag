"""向量化：把文本映射到同一语义空间。

两种实现共用一套接口，切换只改 `EMBED_PROVIDER`：
- `HashEmbedder`：字符 2-gram 哈希到固定维度，**确定性**、零依赖、完全离线；
  语义能力弱，但足以让端到端链路与测试跑通，且同样输入永远同样向量（可复现）。
- `OpenAICompatEmbedder`：任何 OpenAI 兼容的 `/embeddings`（实测用硅基流动的 BGE-M3）。

注意：建库与查询必须用同一个 embedder，否则向量空间不一致，相似度没有意义。
`publish()` 会把 embedder 的标识写进 manifest，`Retriever` 加载时校验。
"""

from __future__ import annotations

import hashlib
import unicodedata
from typing import Protocol

import numpy as np

from app.core.config import get_settings
from app.core.errors import RetryableError
from app.core.logging import get_logger

log = get_logger("app.indexing.embedder")


def _normalize(matrix: np.ndarray) -> np.ndarray:
    """L2 归一化：之后用点积即余弦相似度，省掉每次查询的除法。"""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _bigrams(text: str) -> list[str]:
    """中文没有空格，字符 bigram 是最稳的近似分词；英文与数字原样保留。"""
    cleaned = unicodedata.normalize("NFKC", text).lower()
    cleaned = "".join(ch if ch.isalnum() else " " for ch in cleaned)
    grams: list[str] = []
    for token in cleaned.split():
        if len(token) <= 2:
            grams.append(token)
        else:
            grams.extend(token[i : i + 2] for i in range(len(token) - 1))
    return grams


class Embedder(Protocol):
    """向量化接口。`model_id` 会写进索引清单，用于防止空间错配。"""

    dim: int
    model_id: str

    def embed(self, texts: list[str]) -> np.ndarray: ...

    async def aembed(self, texts: list[str]) -> np.ndarray: ...


class HashEmbedder:
    """确定性哈希向量：把 2-gram 用 sha1 稳定散列到固定桶后累加。"""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.model_id = f"hash-{dim}"

    def _one(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for gram in _bigrams(text):
            digest = hashlib.sha1(gram.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0   # 符号位降低哈希碰撞的偏置
            vector[bucket] += sign
        return vector

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalize(np.vstack([self._one(text) for text in texts]).astype(np.float32))

    async def aembed(self, texts: list[str]) -> np.ndarray:
        # 纯 CPU 且极快，无需线程池
        return self.embed(texts)


class OpenAICompatEmbedder:
    """OpenAI 兼容的 embedding 端点（BGE-M3 等）。"""

    def __init__(self, base_url: str, api_key: str, model: str, dim: int, batch_size: int = 32) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.dim = dim
        self.batch_size = batch_size
        self.model_id = f"api-{model}"

    def _payload(self, batch: list[str]) -> dict[str, object]:
        return {"model": self.model, "input": batch, "encoding_format": "float"}

    def _parse(self, data: dict, expected: int) -> np.ndarray:
        items = sorted(data.get("data", []), key=lambda item: item.get("index", 0))
        vectors = [item.get("embedding") or [] for item in items]
        if len(vectors) != expected or any(not vec for vec in vectors):
            raise RetryableError("embedding 返回条数与请求不一致", detail={"expected": expected})
        matrix = np.asarray(vectors, dtype=np.float32)
        self.dim = int(matrix.shape[1])
        return _normalize(matrix)

    def embed(self, texts: list[str]) -> np.ndarray:
        import httpx

        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if not self.api_key:
            raise RetryableError("EMBED_API_KEY 未配置，无法调用远端 embedding")

        batches: list[np.ndarray] = []
        headers = {"Authorization": f"Bearer {self.api_key}"}
        with httpx.Client(timeout=60.0) as client:
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                try:
                    resp = client.post(f"{self.base_url}/embeddings", json=self._payload(batch), headers=headers)
                    resp.raise_for_status()
                except httpx.HTTPError as exc:
                    raise RetryableError(f"embedding 调用失败：{type(exc).__name__}", detail={"batch": len(batch)}) from exc
                batches.append(self._parse(resp.json(), len(batch)))
        return np.vstack(batches)

    async def aembed(self, texts: list[str]) -> np.ndarray:
        import anyio

        # 建库与查询共用同一实现，避免同步/异步两条路径算出不同向量
        return await anyio.to_thread.run_sync(self.embed, texts)


def get_embedder() -> Embedder:
    """按配置返回向量化实现。远端未配 key 时回落到哈希，并告警（不阻断启动）。"""
    settings = get_settings()
    if settings.embed_provider == "openai_compat":
        if not settings.embed_api_key:
            log.warning("embedder.fallback_to_hash", extra={"reason": "missing_api_key"})
            return HashEmbedder(256)
        return OpenAICompatEmbedder(
            settings.embed_base_url,
            settings.embed_api_key,
            settings.embed_model,
            settings.embed_dim,
            settings.embed_batch_size,
        )
    # stub / local 都回落到确定性哈希
    return HashEmbedder(256)


__all__ = ["Embedder", "HashEmbedder", "OpenAICompatEmbedder", "get_embedder"]
