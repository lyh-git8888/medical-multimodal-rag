"""BM25 稀疏索引：向量管语义，BM25 管"术语精确命中"。

为什么两路都要：医疗检索里大量关键命中是**字面**的——
`ICD-10 编码`、`药品通用名`、`HGB`、`eGFR`。向量对这些短缩写的召回很不稳定，
而 BM25 恰恰擅长；反过来，患者口语描述（"查出贫血怎么办"）BM25 又几乎打不中，
需要向量兜住。所以两路召回再融合。

分词用 jieba：中文没有空格，按字符切会让"血红蛋白"与"白蛋白"共享 bigram 而误配。
"""

from __future__ import annotations

import pickle
from pathlib import Path

import jieba
import numpy as np

from app.core.errors import FatalError
from app.core.logging import get_logger

log = get_logger("app.indexing.bm25_index")

BM25_FILE = "bm25.pkl"

# 停用词只留极少的高频虚词：医疗文本里"低于""升高"这类词是有信息量的，不能去掉
_STOPWORDS = {"的", "了", "和", "与", "或", "是", "在", "有", "为", "对", "及", "等"}


def tokenize(text: str) -> list[str]:
    """jieba 精确模式 + 去停用词与单字（单字噪声大，且会稀释 IDF）。"""
    return [
        word
        for word in jieba.lcut(text)
        if len(word.strip()) > 1 and word not in _STOPWORDS and not word.isspace()
    ]


class BM25Store:
    """把 rank_bm25 的对象与其 id 顺序一起持久化。"""

    def __init__(self, ids: list[str], corpus_tokens: list[list[str]]) -> None:
        from rank_bm25 import BM25Okapi

        self._ids = ids
        self._corpus = corpus_tokens
        # k1/b 用默认值：本项目语料短（~500 字/块），调参收益低于维护成本
        self._bm25 = BM25Okapi(corpus_tokens) if corpus_tokens else None

    def size(self) -> int:
        return len(self._ids)

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        if self._bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = np.asarray(self._bm25.get_scores(tokens), dtype=np.float32)
        take = min(top_k, len(scores))
        top_index = np.argpartition(-scores, take - 1)[:take]
        top_index = top_index[np.argsort(-scores[top_index])]
        # BM25 分数无上界，融合前统一压到 (0,1)：用「相对最高分」归一
        peak = float(scores[top_index[0]]) if len(top_index) else 0.0
        return [
            (self._ids[int(i)], float(scores[i]) / peak if peak > 0 else 0.0)
            for i in top_index
            if scores[i] > 0
        ]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / BM25_FILE).open("wb") as handle:
            pickle.dump({"ids": self._ids, "corpus": self._corpus}, handle)

    @classmethod
    def load(cls, directory: Path) -> "BM25Store":
        path = directory / BM25_FILE
        if not path.exists():
            raise FatalError("BM25 索引文件缺失，请先运行 scripts/build_index.py", detail={"dir": str(directory)})
        with path.open("rb") as handle:
            data = pickle.load(handle)  # noqa: S301 —— 索引由本服务自己生成，不接受外部文件
        return cls(data["ids"], data["corpus"])

    @classmethod
    def build(cls, items: list[tuple[str, str]]) -> "BM25Store":
        ids = [cid for cid, _ in items]
        corpus = [tokenize(text) for _, text in items]
        return cls(ids, corpus)


__all__ = ["BM25Store", "tokenize"]
