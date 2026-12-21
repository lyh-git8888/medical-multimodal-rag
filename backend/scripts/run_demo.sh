#!/usr/bin/env bash
# 一键初始化 demo 环境：建索引 + 启动开发服务器。
#
# 运行前：
#   uv sync       # 或 pip install -e ".[docs]"
#
# 用法：
#   bash scripts/run_demo.sh          # 默认 HashEmbedder + stub LLM，离线就能跑
#   bash scripts/run_demo.sh --port 8000
#   bash scripts/run_demo.sh --rebuild # 强制重建索引（即使 index 目录存在）
#
# 接了真实模型之后：
#   LLM_API_KEY=xxx python -m uvicorn app.main:app --reload
#   EMBED_API_KEY=xxx EMBED_PROVIDER=openai_compat bash scripts/run_demo.sh

set -euo pipefail

cd "$(dirname "$0")/.."

PORT=8001
REBUILD=0
while [[ $# -gt 0 ]]; do
    case $1 in
        --port)   PORT=$2; shift 2;;
        --rebuild) REBUILD=1; shift;;
        *)        echo "未知参数: $1"; exit 1;;
    esac
done

VENV_PY=".venv/bin/python"
if [[ ! -x $VENV_PY ]]; then
    echo "[ERR] 找不到 .venv，请先 uv sync"
    exit 1
fi

# 1) 索引
INDEX_DIR=data/index
if [[ $REBUILD -eq 1 || ! -f $INDEX_DIR/active.json ]]; then
    echo "[INIT] 构建索引"
    $VENV_PY scripts/build_index.py
else
    ACTIVE=$($VENV_PY -c "import json;print(json.load(open('$INDEX_DIR/active.json'))['version'])")
    echo "[OK] 已有索引 $ACTIVE（--rebuild 可重建）"
fi

# 2) 启动
echo
echo "[RUN] uvicorn app.main:app --port $PORT"
echo "      API 文档 http://localhost:$PORT/docs"
echo "      Meta     http://localhost:$PORT/api/v1/meta"
echo
exec $VENV_PY -m uvicorn app.main:app --host 0.0.0.0 --port $PORT
