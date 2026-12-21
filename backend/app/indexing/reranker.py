"""精排：在融合后的候选里再做一次「逐条相关性」判断。

为什么融合之后还要精排：RRF 只看排名不看内容，两条都进前 10 的块可能一条对症一条跑题。
精排模型（bge-reranker）直接给 (query, passage) 打分，能把"字面相似但临床无关"的块压下去。

失败处理（R2，可降级不猜测）：
- 远端超时 / 5xx：退化为本地 bigram 覆盖率分数，并记 `degraded`，报告脚注注明；
- 精排返回空：同样退回融合分。
两条路径都不会让"没有精排"变成"没有证据"。
"""

from __future__ import annotations

import hashlib
from typing import Iterable

from app.core.config import get_settings
from app.core.errors import DegradableError, RerankTimeoutError
from app.core.logging import get_logger

log = get_logger("app.indexing.reranker")


def _bigrams(text: str) -> set[str]:
    cleaned = "".join(ch if ch.isalnum() else " " for ch in text.lower())
    grams: set[str] = set()
    for token in cleaned.split():
        if len(token) <= 2:
            grams.add(token)
        else:
            grams.update(token[i : i + 2] for i in range(len(token) - 1))
    return grams


def _coverage_score(query: str, passage: str) -> float:
    """query 的 bigram 有多少比例出现在候选里——本地降级用，稳定且零依赖。"""
    query_grams = _bigrams(query)
    if not query_grams:
        return 0.0
    return len(query_grams & _bigrams(passage)) / len(query_grams)


def _jitter_free_hash(text: str) -> float:
    """给同分候选一个稳定次序，避免每次查询顺序抖动影响证据编号。"""
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:6], 16) / 0xFFFFFF


def rerank_local(
    query: str,
    candidates: list[tuple[str, float]],
    texts: dict[str, str],
    top_n: int,
) -> list[tuple[str, float]]:
    """本地精排：覆盖率 0.7 + 融合分 0.3，保留融合分的信息。"""
    scored: list[tuple[str, float]] = []
    for chunk_id, fused in candidates:
        text = texts.get(chunk_id, "")
        score = 0.7 * _coverage_score(query, text) + 0.3 * fused
        scored.append((chunk_id, score))
    scored.sort(key=lambda item: (-item[1], _jitter_free_hash(item[0])))
    return scored[:top_n]


def rerank_remote(
    query: str,
    candidates: list[tuple[str, float]],
    texts: dict[str, str],
    top_n: int,
) -> list[tuple[str, float]]:
    """调用 OpenAI 兼容的 /rerank 端点。失败一律抛可降级异常，由调用方兜底。"""
    import httpx

    settings = get_settings()
    documents = [texts.get(cid, "") for cid, _ in candidates]
    if not any(documents):
        return rerank_local(query, candidates, texts, top_n)

    payload = {
        "model": settings.rerank_model,
        "query": query,
        "documents": documents,
        "top_n": top_n,
        "return_documents": False,
    }
    headers = {"Authorization": f"Bearer {settings.rerank_api_key}"}
    try:
        with httpx.Client(timeout=float(settings.rerank_timeout_s)) as client:
            resp = client.post(f"{settings.rerank_base_url.rstrip('/')}/rerank", json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
    except httpx.TimeoutException as exc:
        raise RerankTimeoutError("精排服务超时", detail={"candidates": len(candidates)}) from exc
    except httpx.HTTPError as exc:
        raise DegradableError(f"精排服务不可用：{type(exc).__name__}") from exc

    results = data.get("results") or []
    ranked: list[tuple[str, float]] = []
    for item in results:
        index = item.get("index")
        if not isinstance(index, int) or index >= len(candidates):
            continue
        score = float(item.get("relevance_score", 0.0))
        ranked.append((candidates[index][0], max(0.0, min(1.0, score))))
    if not ranked:
        raise DegradableError("精排返回空结果", detail={"candidates": len(candidates)})
    ranked.sort(key=lambda item: -item[1])
    return ranked[:top_n]


def rerank(
    query: str,
    candidates: list[tuple[str, float]],
    texts: dict[str, str],
    top_n: int,
    provider: str | None = None,
) -> list[tuple[str, float]]:
    """按配置选择精排实现。`provider` 显式传入主要便于测试。"""
    settings = get_settings()
    mode = provider or settings.rerank_provider
    if mode == "openai_compat" and settings.rerank_api_key:
        return rerank_remote(query, candidates, texts, top_n)
    return rerank_local(query, candidates, texts, top_n)


def ensure_texts(items: Iterable[str]) -> dict[str, str]:
    """占位：便于测试替换成固定文本表。"""
    return {item: item for item in items}


__all__ = ["rerank", "rerank_local", "rerank_remote"]
