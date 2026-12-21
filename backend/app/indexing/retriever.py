"""检索器：把「多路 query」变成「带页码的证据」，供 ⑤ 节点直接使用。

融合采用加权 RRF：
    score(d) = Σ_q [ w_dense/(k+rank_dense) + w_sparse/(k+rank_sparse) ]
RRF 只看排名，天然抹平"向量相似度 0.83 与 BM25 分数 12.7 量纲不同"的问题；
加权则让"更信语义"或"更信术语"可调（默认 0.6/0.4）。

索引缺失时的行为：用内置演示语料在内存里建一套临时索引，并在 `degraded` 里写明
`index_fallback`。这样新环境 `uvicorn` 起来就能跑通全链路，
但日志与报告脚注都会明确指出"当前不是正式索引"，不会被误当成生产数据。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path

from app.core.config import get_settings
from app.core.errors import DegradableError
from app.core.logging import get_logger
from app.core.schemas import Evidence
from app.indexing.bm25_index import BM25Store
from app.indexing.embedder import Embedder, get_embedder
from app.indexing.reranker import rerank
from app.indexing.vector_store import LocalVectorStore

log = get_logger("app.indexing.retriever")

# 内置演示语料：仅用于「索引尚未构建」时让链路可跑通，永远不会写进正式索引
_FALLBACK_DOCS: list[dict[str, object]] = [
    {
        "chunk_id": "demo-ida-p012-000", "source_file": "缺铁性贫血诊疗指南.pdf", "page": 12, "section": "诊断标准",
        "text": "缺铁性贫血诊断：血红蛋白成年男性低于 130 g/L、女性低于 120 g/L，平均红细胞体积低于 80 fL "
                "提示小细胞低色素性贫血，需结合铁代谢检查，血清铁蛋白低于 15 微克每升支持缺铁。",
        "kb_type": "guideline",
    },
    {
        "chunk_id": "demo-trans-p008-000", "source_file": "临床输血技术规范.pdf", "page": 8, "section": "红细胞输注指征",
        "text": "血红蛋白低于 60 g/L，或低于 70 g/L 且伴心肺代偿症状时，考虑输注红细胞悬液。",
        "kb_type": "guideline",
    },
    {
        "chunk_id": "demo-nodule-p005-000", "source_file": "肺结节诊治共识.pdf", "page": 5, "section": "随访策略",
        "text": "实性结节直径小于 8 毫米按风险分层随访；磨玻璃结节直径大于等于 6 毫米建议 3 至 6 个月复查薄层 CT。",
        "kb_type": "guideline",
    },
    {
        "chunk_id": "demo-dapt-p003-000", "source_file": "抗血小板药物说明书.pdf", "page": 3, "section": "药物相互作用",
        "text": "阿司匹林与氯吡格雷联用为双联抗血小板治疗，用于急性冠脉综合征或支架术后，联合使用出血风险增加，"
                "需由医生评估获益与风险，不可自行联用。",
        "kb_type": "drug",
    },
    {
        "chunk_id": "demo-hba1c-p021-000", "source_file": "糖尿病诊疗指南.pdf", "page": 21, "section": "诊断标准",
        "text": "糖化血红蛋白反映近 2 至 3 个月平均血糖水平，正常范围 4% 至 6%，大于等于 6.5% 可作为糖尿病诊断依据之一。",
        "kb_type": "guideline",
    },
    {
        "chunk_id": "demo-k-p007-000", "source_file": "电解质紊乱处理规范.pdf", "page": 7, "section": "危急值处理",
        "text": "血钾高于 5.5 mmol/L 需复查排除溶血；高于 6.5 mmol/L 或伴心电图改变属危急值，需立即处理。",
        "kb_type": "guideline",
    },
]


@dataclass
class RetrievalResult:
    evidence: list[Evidence] = field(default_factory=list)
    degraded: list[dict[str, object]] = field(default_factory=list)
    stats: dict[str, object] = field(default_factory=dict)
    version: str = ""


class Retriever:
    """一次装配、多次查询。线程安全：只读索引，无内部可变状态。"""

    def __init__(
        self,
        chunks: list[dict[str, object]],
        store: LocalVectorStore,
        bm25: BM25Store,
        embedder: Embedder,
        version: str,
    ) -> None:
        self._chunks = {str(item["chunk_id"]): item for item in chunks}
        self._texts = {cid: str(item.get("text", "")) for cid, item in self._chunks.items()}
        self._store = store
        self._bm25 = bm25
        self._embedder = embedder
        self.version = version

    @property
    def size(self) -> int:
        return len(self._chunks)

    # ---------------- 装配 ----------------
    @classmethod
    def from_directory(cls, directory: Path, embedder: Embedder, version: str) -> "Retriever":
        from app.indexing.publisher import load_chunks

        chunks = load_chunks(directory)
        return cls(
            chunks,
            LocalVectorStore.load(directory),
            BM25Store.load(directory),
            embedder,
            version,
        )

    @classmethod
    def fallback(cls, embedder: Embedder) -> "Retriever":
        chunks = [dict(item) for item in _FALLBACK_DOCS]
        ids = [str(item["chunk_id"]) for item in chunks]
        texts = [f"{item['source_file']} {item['section']}\n{item['text']}" for item in chunks]
        vectors = embedder.embed(texts)
        return cls(
            chunks,
            LocalVectorStore(ids, vectors),
            BM25Store.build([(cid, text) for cid, text in zip(ids, texts)]),
            embedder,
            "demo",
        )

    # ---------------- 查询 ----------------
    async def search(
        self,
        queries: list[str],
        top_k: int,
        top_n: int,
        min_score: float = 0.0,
    ) -> RetrievalResult:
        settings = get_settings()
        if not queries:
            return RetrievalResult(version=self.version)

        merged: dict[str, float] = {}
        for query in queries:
            dense = await self._dense(query, top_k)
            sparse = self._sparse(query, top_k)
            for chunk_id, score in self._rrf(dense, sparse, settings.rrf_k,
                                             settings.dense_weight, settings.sparse_weight):
                merged[chunk_id] = merged.get(chunk_id, 0.0) + score

        candidates = sorted(merged.items(), key=lambda item: -item[1])[:top_k]
        degraded: list[dict[str, object]] = []

        try:
            ranked = await asyncio.to_thread(
                rerank, " ".join(queries), candidates, self._texts, top_n
            )
        except DegradableError as exc:
            # R2：精排失败退化为融合分，明确记下来，报告脚注要写
            ranked = candidates[:top_n]
            degraded.append({
                "node": "retrieve",
                "code": getattr(getattr(exc, "code", None), "value", "rerank_failed"),
                "layer": "R2",
                "detail": getattr(exc, "detail", {}) or {},
            })
            log.warning("retriever.rerank_degraded", extra={"reason": degraded[-1]["code"]})

        if not ranked and candidates:
            ranked = candidates[:top_n]
            degraded.append({
                "node": "retrieve", "code": "rerank_empty", "layer": "R2",
                "detail": {"candidates": len(candidates)},
            })

        evidence: list[Evidence] = []
        for chunk_id, score in ranked:
            if score < min_score:
                continue
            item = self._chunks.get(chunk_id)
            if item is None:
                continue
            evidence.append(
                Evidence(
                    chunk_id=chunk_id,
                    source_file=str(item.get("source_file", "")),
                    page=int(item.get("page", 1)),
                    section=str(item.get("section", "")),
                    score=round(float(score), 4),
                    snippet=self._texts[chunk_id][:200],
                    index_version=self.version,
                )
            )

        return RetrievalResult(
            evidence=evidence,
            degraded=degraded,
            stats={"queries": len(queries), "candidates": len(candidates), "returned": len(evidence)},
            version=self.version,
        )

    async def _dense(self, query: str, top_k: int) -> list[tuple[str, float]]:
        vector = (await self._embedder.aembed([query]))[0]
        hits = self._store.search(vector, top_k)
        return [(hit.chunk_id, hit.score) for hit in hits]

    def _sparse(self, query: str, top_k: int) -> list[tuple[str, float]]:
        return self._bm25.search(query, top_k)

    @staticmethod
    def _rrf(
        dense: list[tuple[str, float]],
        sparse: list[tuple[str, float]],
        k: int,
        dense_weight: float,
        sparse_weight: float,
    ) -> list[tuple[str, float]]:
        fused: dict[str, float] = {}
        for rank, (chunk_id, _) in enumerate(dense):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + dense_weight / (k + rank + 1)
        for rank, (chunk_id, _) in enumerate(sparse):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + sparse_weight / (k + rank + 1)
        return sorted(fused.items(), key=lambda item: -item[1])


_retriever: Retriever | None = None
_retriever_key: tuple[str, str] | None = None


def _resolve_active_version(index_root: Path) -> tuple[Path, str]:
    """读根目录下的 active.json 拿到最新发布版本，拼出实际索引目录。

    publisher 会在 index_root 下写 active.json，然后在 index_root/<version>/ 下放向量文件；
    settings.index_path 是 index_root/index_version（带版本号），retriever 不能直接用它，
    必须先读 active.json 再拼子目录。
    """
    from app.indexing.publisher import active_version

    version = active_version(index_root)
    return index_root / version, version


def get_retriever() -> Retriever:
    """进程内单例。每次 build_index 后 active.json 变了 → version 变了 → 自动重建。"""
    global _retriever, _retriever_key
    settings = get_settings()
    embedder = get_embedder()
    # 用根目录（active.json 在根目录，不在子版本目录）
    index_root = settings.vector_index_dir
    try:
        _active_dir, _active_version = _resolve_active_version(index_root)
    except Exception:
        _active_version = settings.index_version
        _active_dir = index_root / settings.index_version
    key = (str(_active_dir), embedder.model_id)
    if _retriever is not None and _retriever_key == key:
        return _retriever

    try:
        _retriever = Retriever.from_directory(_active_dir, embedder, _active_version)
        log.info("retriever.loaded", extra={"version": _active_version, "chunks": _retriever.size})
    except Exception as exc:  # 索引缺失 / 版本不符 / 文件损坏 → 回落到演示索引
        log.warning("retriever.fallback", extra={"reason": type(exc).__name__, "path": str(_active_dir)})
        _retriever = Retriever.fallback(embedder)
    _retriever_key = key
    return _retriever


def reset_retriever() -> None:
    """索引发布后调用，让下一次查询重新加载。"""
    global _retriever, _retriever_key
    _retriever = None
    _retriever_key = None


__all__ = ["RetrievalResult", "Retriever", "get_retriever", "reset_retriever"]
