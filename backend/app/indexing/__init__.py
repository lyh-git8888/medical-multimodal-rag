"""检索层：分块 → 向量化 → 双路索引 → 融合 → 精排。

对外只暴露两件事：`get_retriever()` 拿检索器，`publish()` 发布新索引版本。
"""

from app.indexing.publisher import publish
from app.indexing.retriever import get_retriever, reset_retriever

__all__ = ["get_retriever", "publish", "reset_retriever"]
