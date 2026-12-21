# 多模态医疗辅助诊断 RAG · 后端 Dockerfile
#
# 三阶段：
#   1.  builder  用 uv 装依赖 + 种子数据（含 PDF/DOCX extra）
#   2.  runtime  纯 Python 3.12 slim + 拷贝 venv + 代码（镜像 ≤ 200MB）
#   3.  启动     可选 build_index.py（首次起容器时构建内置索引）
#
# 用法：
#   docker build -t medical-rag-backend .
#   docker run -p 8000:8000 --env-file .env medical-rag-backend
#
# 生产建议：docker compose up（见 compose.yml），会挂 volumes 持久化 uploads / index / sqlite。

# ---------- builder ----------
FROM python:3.12-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl && \
    rm -rf /var/lib/apt/lists/*

# uv 官方安装脚本
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# 先只装依赖（缓存友好：pyproject 变了才重跑）
# 注意：项目目录无 uv.lock（根目录有，backend 独立），所以不 --frozen；
# 若后续在 backend/ 下生成 uv.lock，直接加 --frozen 即可复用到这里
COPY pyproject.toml ./
RUN uv sync --all-extras --no-dev

# 再拷源码 + 种子数据（这层频繁变但依赖层已缓存）
COPY app ./app
COPY scripts ./scripts
COPY data ./data

# ---------- runtime ----------
FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="medical-rag-backend"
LABEL org.opencontainers.image.description="多模态医疗影像辅助诊断与 RAG 智能问答系统 · 后端"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    # 应用入口（相对容器 cwd=/app）
    PYTHONPATH=/app \
    APP_ENV=prod

# 运行时只留必要 CA 证书（uv 自带 venv，不需要再装依赖）
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system app && useradd --system --gid app --home /app app

WORKDIR /app

COPY --from=builder --chown=app:app /app /app

USER app
EXPOSE 8000

# 默认启动：先检查索引，不存在则 build_index（离线 HashEmbedder 跑）；然后 uvicorn
# 已存在索引时 build_index.py 会检测到 active.json 直接退出，几乎无开销
CMD ["bash", "-lc", \
     "if [ ! -f data/index/active.json ]; then .venv/bin/python scripts/build_index.py; fi && \
      .venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000"]
