#!/usr/bin/env python3
"""一键构建 RAG 索引。

用法：
    # 用默认 data/kb 目录 + 默认 embedder（HashEmbedder，无需 API Key）
    uv run python scripts/build_index.py

    # 指定目录
    uv run python scripts/build_index.py --kb-dir data/kb

    # 指定 embedder（接 SiliconFlow BGE-M3）
    uv run python scripts/build_index.py --embed-provider openai_compat \\
        --embed-base-url https://api.siliconflow.cn/v1 \\
        --embed-api-key $SF_KEY

    # 指定版本（不指定会自动生成 vYYYYMMDDHHMMSS 格式）
    uv run python scripts/build_index.py --version demo-v1

退出码：0=成功，1=参数错误，2=索引构建失败。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 让 scripts/ 下的脚本能 import app/ 包（即使不 pip install -e .）
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from app.core.logging import setup_logging
from app.indexing.chunker import chunk_documents
from app.indexing.embedder import get_embedder
from app.indexing.publisher import publish
from app.ingestion.loader import load_dir

# CLI parser 放最顶层，确保 --help 跑在任何业务 import 之前
parser = argparse.ArgumentParser(description="构建 RAG 索引")
parser.add_argument("--kb-dir", type=Path, default=Path("data/kb"), help="原始知识源目录（md/txt/pdf/docx）")
parser.add_argument("--embed-provider", type=str, choices=["stub", "openai_compat", "local"], default=None,
                    help="不填则用 settings.embed_provider；填了会覆盖环境变量")
parser.add_argument("--embed-base-url", type=str, default=None)
parser.add_argument("--embed-api-key", type=str, default=None)
parser.add_argument("--embed-model", type=str, default=None)
parser.add_argument("--index-dir", type=Path, default=None, help="不填则用 settings.vector_index_dir")
parser.add_argument("--version", type=str, default=None, help="不填自动生成 vYYYYMMDDHHMMSS 格式")
parser.add_argument("--kb-type", type=str, default="guideline", help="文档类型标签（guideline/label/sample 等）")
parser.add_argument("--keep", type=int, default=None, help="保留版本数，不填用配置里的 KEEP_VERSIONS")


def _override_config(**kwargs) -> None:
    """CLI 覆盖 config 中的 embedder 相关字段。

    我们用 Pydantic settings，想动态改字段必须先调 internal 方法，
    否则 settings 是单例 immutable。这里只在当前进程内生效，不影响 .env。
    """

    # Settings 用了 settings pydantic v2 的 BaseSettings，fields_set 在初始化后是 frozen 集合；
    # 但我们可以直接改 settings 的属性（字段没有 frozen=True），只是下次 get_settings() 会返回缓存值。
    from app.core.config import get_settings

    settings = get_settings()
    for key, value in kwargs.items():
        if value is None:
            continue
        setattr(settings, key, value)


def main() -> int:
    setup_logging()
    args = parser.parse_args()

    # 覆盖 embedder 配置
    embed_overrides = {
        "embed_provider": args.embed_provider,
        "embed_base_url": args.embed_base_url,
        "embed_api_key": args.embed_api_key,
        "embed_model": args.embed_model,
    }
    if any(v is not None for v in embed_overrides.values()):
        _override_config(**embed_overrides)

    kb_dir: Path = args.kb_dir
    if not kb_dir.is_dir():
        print(f"[ERR] KB 目录不存在: {kb_dir}")
        print("[HINT] 可在 backend/data/kb/ 放入 md/txt 文件，或用 --kb-dir 指定")
        return 1

    # 1) 加载
    print(f"[1/3] 加载 {kb_dir}")
    docs = load_dir(kb_dir, kb_type=args.kb_type)
    if not docs:
        print("[ERR] KB 目录为空或无可解析文件")
        return 1
    print(f"      文档 {len(docs)} 页（md 按段、pdf 按页算）")

    # 2) 切块
    print("[2/3] 切块")
    chunks = chunk_documents(docs)
    print(f"      {len(chunks)} 块，平均 {sum(len(c.text) for c in chunks) // max(len(chunks), 1)} 字")

    # 3) 发布
    print("[3/3] 发布")
    embedder = get_embedder()
    print(f"      embedder = {embedder.model_id} (dim={embedder.dim})")
    try:
        report = publish(
            chunks,
            version=args.version,
            embedder=embedder,
            index_dir=args.index_dir,
        )
    except Exception as exc:
        print(f"[ERR] 发布失败: {type(exc).__name__}: {exc}")
        return 2

    print()
    print("[OK] 发布成功")
    print(f"  version   = {report.version}")
    print(f"  path      = {report.path}")
    print(f"  chunks    = {report.chunks}")
    print(f"  docs      = {report.docs}")
    print(f"  embedder  = {report.embed_model}")
    print(f"  pruned    = {report.pruned} 旧版本")
    return 0


if __name__ == "__main__":
    sys.exit(main())
