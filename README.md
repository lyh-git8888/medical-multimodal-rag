# 多模态医疗影像辅助诊断与 RAG 智能问答系统 · 后端

面向「图片 + 文本」的医疗报告解读服务：**多模态图文理解 → 统一中间表示（IR）→ 医学知识 RAG → 图约束多节点推理 → 三段式解读报告 → 溯源校验**。

核心目标不是「让大模型说点什么」，而是**每条断言都必须挂得住证据**：claim 级强制引用、无依据拒答、中低置信转人工。

> 开箱即跑：所有模型默认 `stub`，不填任何 API Key 也能完成建索引、跑通完整解读链路。

---

## 目录

- [核心特性](#核心特性)
- [架构总览](#架构总览)
- [快速开始](#快速开始)
- [接口清单](#接口清单)
- [配置说明](#配置说明)
- [目录结构](#目录结构)
- [测试与质量](#测试与质量)
- [接入真实模型](#接入真实模型)
- [设计决策](#设计决策)
- [已知限制](#已知限制)
- [免责声明](#免责声明)

---

## 核心特性

| 能力 | 实现要点 |
|---|---|
| **图文理解** | Qwen-VL 版面理解 + 字段抽取，PaddleOCR 兜底手写/低质量图片并标置信度（**只补不覆盖** VLM 结果） |
| **统一 IR** | 抽取结果归一为标准术语（检验项标准名 / 药品通用名 / ICD 诊断），异常指标对照参考区间自动打标（偏高 / 偏低 / **危急值**） |
| **混合检索** | 向量（numpy/pgvector）+ BM25 双路召回 → 精排 → 带页码与章节的证据片段，引用可回溯 |
| **图约束推理** | LangGraph 8 节点 + 4 条件路由，固定拓扑 + 共享预算（补检索 ≤3 / 重写 ≤2），不允许无限循环 |
| **幻觉治理** | claim 级一致性校验，报告每条断言必须挂引用；置信度三因子驱动**三路出口**：拒答 / 转人工 / 出报告 |
| **危急值快通道** | 不跳推理：三层复核（量级 / 单位 / OCR 交叉）→ 单轮推理 → **出口强制人工确认** |
| **异常分层** | R1 可重试（退避重试）/ R2 可降级（走规则 fallback 并记 `degraded`）/ R3 致命（直接转人工），不搞一刀切 |
| **可观测** | SSE 逐节点推送进度、Agent 轨迹、审核队列按危急值置顶、调阅审计 |

---

## 架构总览

```
┌─ 网关层（图外，确定性代码）─────────────────────────────────┐
│ 鉴权 · 限流 · 脱敏 · 图片质量检测 · 异常分层 R1/R2/R3        │
└────────────────────────┬───────────────────────────────────┘
                         ▼
   ┌─── LangGraph StateGraph（图内 8 节点）──────────────────┐
   │                                                        │
   │  triage ──► doc_understand ──► ir_normalize ──► retrieve│
   │    │              │                  │             │    │
   │    │ 知识问答旁路  │                  │ 危急值快通道 │    │
   │    └──────────────┴──────────────────┴─────────────┘    │
   │                         ▼                              │
   │                      reason ◄──── 证据缺口回灌           │
   │                         ▼                              │
   │                      report ──► verify ──► 出口路由      │
   │                                   │                    │
   │                     ┌─────────────┼─────────────┐      │
   │                     ▼             ▼             ▼      │
   │                  拒答        转人工审核       出报告     │
   └────────────────────────────────────────────────────────┘
```

8 个节点：`triage` / `doc_understand` / `ir_normalize` / `retrieve` / `reason` / `report` / `verify` + 出口路由；统一 State 贯通 `fields / evidence / hypotheses / claims / verification`。

完整状态图见 [docs/00-工作流状态图.svg](docs/00-工作流状态图.svg)。

---

## 快速开始

### 方式一：本地（uv）

```bash
cd backend

# 1. 装依赖（Python 3.12）
uv sync

# 2. 配置（默认全 stub，可直接用）
cp .env.example .env

# 3. 建索引（读 data/kb 下种子知识库，离线 HashEmbedder，几秒完成）
.venv/bin/python scripts/build_index.py

# 4. 启动
.venv/bin/python -m uvicorn app.main:app --reload --port 8000
```

或一条命令搞定 3+4：

```bash
bash scripts/run_demo.sh          # 首次自动建索引后启动
bash scripts/run_demo.sh --rebuild --port 8080
```

### 方式二：Docker

```bash
cd backend
cp .env.example .env              # 改 JWT_SECRET，其余可保持默认
docker compose up --build
```

首次启动容器会自动执行 `build_index.py`；索引与上传件通过 volume 持久化，重启不重建。

### 验证

```bash
# 存活 / 就绪
curl localhost:8000/healthz
curl localhost:8000/readyz

# 运行态元信息（当前索引版本、生效模型）
curl localhost:8000/api/v1/meta

# 检索是否命中真实知识库（不是 demo 兜底）
curl "localhost:8000/api/v1/meta/config"
```

---

## 接口清单

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/healthz` | 存活探针（不查任何依赖） |
| GET | `/readyz` | 就绪探针（查 SQLite / 索引） |
| GET | `/api/v1/meta` | 运行态元信息 |
| GET | `/api/v1/meta/config` | 当前生效配置（**API Key 已脱敏**） |
| POST | `/api/v1/documents` | 上传图片/PDF，返回 `ref` |
| GET | `/api/v1/documents/{ref}/meta` | 上传件元信息 |
| POST | `/api/v1/analysis` | **发起一次解读**（同步返回结果或转人工） |
| GET | `/api/v1/analysis/stream` | SSE：逐节点推送解读进度 |
| GET | `/api/v1/analysis/{trace_id}` | 查线程状态（断线重连） |
| GET | `/api/v1/analysis/{trace_id}/evidence` | 该次诊断使用的证据 + citation_map + 校验结果（审核用） |
| GET | `/api/v1/analysis/{trace_id}/report` | 报告正文 + claims + 出口 + 置信度 |
| POST | `/api/v1/analysis/{trace_id}/review` | 提交人工审核结论 |
| GET | `/api/v1/reviews` | 待审核队列（危急值置顶，`severity=high`） |

鉴权：`Authorization: Bearer <JWT>`。无 token 按匿名患者处理，能力受限；审核类接口需要 `REVIEW_APPROVE` 权限。

### 调用示例

```bash
# 1. 上传检验单
curl -X POST localhost:8000/api/v1/documents \
  -F "files=@lab.png" -F "doc_type=lab_report"

# 2. 发起解读（带问题）
curl -X POST localhost:8000/api/v1/analysis \
  -H 'Content-Type: application/json' \
  -d '{"trace_id":"t-001","refs":["<上一步返回的 ref>"],"question":"帮我看下血钾 6.8 该怎么办"}'

# 3. 看证据链
curl -H "Authorization: Bearer $TOKEN" \
  localhost:8000/api/v1/analysis/t-001/evidence

# 4. 待审核队列
curl -H "Authorization: Bearer $TOKEN" localhost:8000/api/v1/reviews
```

---

## 配置说明

全部配置见 [backend/.env.example](backend/.env.example)，共 78 项，**默认值即可跑通**。关键几组：

| 分组 | 变量 | 默认 | 说明 |
|---|---|---|---|
| 应用 | `APP_ENV` | `dev` | `dev` / `test` / `prod` |
| 鉴权 | `JWT_SECRET` | dev 占位 | **生产必须替换，长度 ≥ 32** |
| 持久化 | `STATE_DB_PATH` | `./data/state.sqlite3` | 无 Redis/PG，用 SQLite 落 checkpointer |
| 索引 | `VECTOR_INDEX_DIR` | `./data/index` | 根目录放 `active.json`，版本子目录存向量 |
| 索引 | `VECTOR_BACKEND` | `local` | `local`（numpy 暴力检索）/ `pgvector` |
| 检索 | `EMBED_PROVIDER` | `stub` | `stub` / `openai_compat` / `local` |
| 推理 | `LLM_PROVIDER` | `stub` | `stub` / `deepseek` / `openai_compat` |
| 图文 | `VLM_PROVIDER` | `stub` | `stub` / `openai_compat` |

**索引版本化**：`build_index.py` 每次发布生成 `data/index/v<时间戳>/`，最后原子写 `active.json`。检索层读 `active.json` 解析真实版本，**新索引发布后 Retriever 单例自动重建**，无需重启服务。

---

## 目录结构

```
02-多模态医疗影像辅助诊断RAG/
├── README.md
├── docs/                       # 架构设计文档（状态图 + 5 份设计说明）
└── backend/
    ├── app/
    │   ├── main.py                 # FastAPI 装配 + 中间件 + 路由挂载
    │   ├── core/                   # 配置 / 日志 / 异常分层 / 鉴权 / 限流 / 脱敏
    │   ├── agent/                  # LangGraph 图：state / nodes / graph / routers
    │   │                           # / runtime / budget / guardrails
    │   ├── api/                    # 路由：analysis / documents / reviews / health / aux
    │   ├── indexing/               # RAG：loader / chunker / embedder / vector / bm25 / rerank
    │   │                           #      / retriever / publisher
    │   ├── doc_understanding/      # vlm_client / ocr_engine / preprocess / extractor
    │   │                           # / merger / schema_validator + templates/
    │   ├── ir/                     # 术语归一 / 参考区间 / 危急值三层复核
    │   ├── ingestion/              # 单次请求的输入装载与校验
    │   └── llm/                    # LLM 客户端 + prompt 模板
    ├── data/
    │   ├── kb/                     # 种子知识库（3 份指南，入库）
    │   ├── ir/                     # IR 词典：term_dict / ref_range / critical（入库）
    │   ├── index/                  # 向量索引（生成物，不入库）
    │   └── uploads/                # 上传件（生成物，不入库）
    ├── scripts/
    │   ├── build_index.py          # 一键建库（--kb-dir / --version / --embed-provider）
    │   └── run_demo.sh             # 建索引 + 启动 dev server
    ├── Dockerfile
    ├── docker-compose.yml
    ├── pyproject.toml
    └── .env.example
```

依赖方向严格单向：`api → agent → {indexing, doc_understanding, ir, llm} → core`。

---

## 测试与质量

```bash
cd backend

# 静态检查
.venv/bin/ruff check app scripts
.venv/bin/ruff format --check app scripts

# 端到端冒烟：建索引 → 检索命中 → 发起解读
.venv/bin/python scripts/build_index.py
bash scripts/run_demo.sh
```

索引自检（确认命中的是真实知识库而非内置 demo 兜底）：

```bash
.venv/bin/python - <<'PY'
from app.indexing.retriever import get_retriever
r = get_retriever()
print("index_version:", r.version)
for q in ["血红蛋白偏低 临床意义", "血钾 6.8 怎么处理", "阿司匹林 氯吡格雷 相互作用"]:
    for e in r.retrieve(q, top_k=2):
        print(f"{q} → {e.source_file} | {e.section} | score={e.score:.3f}")
PY
```

---

## 接入真实模型

默认 `stub` 是为了让新环境零成本跑通。要接真模型，只改 `.env`：

```bash
# LLM：DeepSeek 或任意 OpenAI 兼容端点
LLM_PROVIDER=deepseek
LLM_BASE_URL=https://api.deepseek.com
LLM_API_KEY=sk-...
LLM_MODEL=deepseek-chat

# 向量：BGE-M3（硅基流动 / 自建）
EMBED_PROVIDER=openai_compat
EMBED_BASE_URL=https://api.siliconflow.cn/v1
EMBED_API_KEY=sk-...
EMBED_MODEL=BAAI/bge-m3
EMBED_DIM=1024

# 图文理解：Qwen-VL
VLM_PROVIDER=openai_compat
VLM_MODEL=Qwen/Qwen2.5-VL-72B-Instruct
```

改完**必须重建索引**（embedding 维度变了旧索引不可用）：

```bash
.venv/bin/python scripts/build_index.py --embed-provider openai_compat
```

LLM 不可用不会拖垮整单：调用失败按 R2 降级走规则 fallback，响应里 `degraded` 字段记录降级节点与原因。

---

## 设计决策

| 决策 | 理由 |
|---|---|
| 在线解读用 **ReAct（LangGraph 图约束版）** | 检索什么依赖抽出的指标与缺失项，无法预先规划；但纯 ReAct 会无限循环 |
| 固定 8 节点拓扑 + 共享预算 | 医疗场景容不得幻觉与死循环，校验必须强制出口 |
| 预检下沉网关、闸门并入校验末端 | 确定性代码不占图节点与 LLM 预算；出口逻辑集中一处不易漏 |
| 校验可**回灌检索**，不只是重写 | 缺口是「证据里没有」，重写再多轮也补不出来——先补证据、再改表述 |
| 图文理解只做抽取，解读放推理节点 | 抽取是确定性任务，解读需要证据；混在一起就保证不了「每条断言有出处」 |
| 统一 IR 而非按单据类型分链路 | 下游只认标准术语，新增单据类型不引发链路分叉 |
| 报告 claim 化而非句级挂引用 | 句级强制引用会把报告写成证据拼接；claim 才是最小可校验单元 |
| 危急值不跳推理 | 危急值最需要判断真假，跳推理等于让模板替系统担责 |
| 异常分 R1/R2/R3 | 一刀切转人工会被 429/超时打爆队列；降级只降获取方式，不降「有没有证据」 |

架构文档全量索引见 [docs/](docs/)：

| 文档 | 内容 |
|---|---|
| [docs/00-工作流状态图.svg](docs/00-工作流状态图.svg) | 完整工作流状态图：网关层 + 图内节点、旁路与快通道、双循环预算、三路出口 |
| [docs/01-需求与整体数据流.md](docs/01-需求与整体数据流.md) | 场景约束、端到端链路、State 契约、三路出口、异常分层 |
| [docs/02-Agent范式选型.md](docs/02-Agent范式选型.md) | 为什么 ReAct 而非 Plan-and-Execute / Reflexion / ToT / Router |
| [docs/03-LangGraph显式图约束.md](docs/03-LangGraph显式图约束.md) | 节点收敛理由、State/Node/Edge/条件路由、共享预算、checkpointer 与 interrupt |
| [docs/04-目录架构与模块划分.md](docs/04-目录架构与模块划分.md) | 节点↔边↔模块映射、网关层与扩展路径、依赖方向 |
| [docs/05-开发计划.md](docs/05-开发计划.md) | MVP 验收定义、M0–M8 里程碑与验收标准 |

---

## 已知限制

- **pgvector 仅留接口**：`VECTOR_BACKEND=pgvector` 目前抛 `NotImplemented`，生产化需补实现；当前用 numpy 暴力检索，万级 chunk 内性能足够。
- **MCP 未实现**：MCP 工具生态（检索 / 指标换算 / 参考区间 / 药品禁忌）目前为本地函数直调，未接协议层；外部临床知识库对接留待后续。
- **OCR 为可选依赖**：PaddleOCR 未安装时降级（`degraded` 记录），不阻塞主链路。
- **无前端**：本仓库只有后端；`CORS_ORIGINS` 已预留前端 dev server 地址。
- **种子知识库仅 3 份**：用于打通链路与演示检索，非临床可用知识库。
- **单机 SQLite**：checkpointer 用 SQLite，多实例部署需换 Redis / PostgreSQL。

---

## 免责声明

本项目为**技术验证与教学演示**用途，输出内容不构成任何医疗建议，不得用于实际临床诊断与治疗决策。任何医疗行为请遵循执业医师的判断。仓库内知识库内容为公开指南摘录整理，仅用于验证检索链路。
