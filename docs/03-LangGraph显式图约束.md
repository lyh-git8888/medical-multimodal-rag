# 三、LangGraph 显式图约束：图内七节点 + 双预算

> 本质：显式图约束不是禁止 LLM 做决策，而是把 LLM 的决策限制在一个预先定义好、有限的跳转集合里。
> 本版在九节点首版基础上做了四处结构性修正：**网关外置、校验可回灌检索、异常分层、危急值不跳过推理**。修改理由见 §5。

## 1. 为什么从九节点收敛到七节点

| 首版节点 | 本版位置 | 收敛理由 |
|---|---|---|
| ① 调度预检 | **网关层（图外）** | JWT、脱敏、图片质量检测全是确定性代码，不需要 State 流转，也不该占用 LLM 预算 |
| ② 路由分诊 | 图内节点 ② | 需要写入初始 State 并支持一次重分诊，保留在图内 |
| ③ 图文理解 | 图内节点 ③ | 多图时是 map-reduce 子图，必须由图承载 |
| ④ IR 归一 | 图内节点 ④ | 术语归一 + 参考区间打标，是"单据 → 统一结构"的唯一收敛点 |
| ⑤ 知识检索 | 图内节点 ⑤ | 首轮批量检索，与 ⑥ 内层单点补查分工 |
| ⑥ 推理鉴别 | 图内节点 ⑥ | ReAct 子循环仍保留，但出入口更窄 |
| ⑦ 报告生成 | 图内节点 ⑦ | 输出改为 claim 化 |
| ⑧ 溯源校验 | 图内节点 ⑧（前半段） | 输出 claim 级缺口，可回灌 ⑤ |
| ⑨ 置信度闸门 | 图内节点 ⑧（后半段）+ 出口路由 | 阈值比较是纯函数，不值得单独占一个节点和一次快照 |

图内 7 个节点 + 1 个人工审核节点（interrupt）。对外叙述仍是"九环节"，其中预检与闸门下沉到图外的网关与出口路由——这样既不丢链路完整性，也不让图被无意义的步骤稀释。

## 2. 机制拆解

### M1 State Schema —— 定义“能在节点间流动什么”

| 字段 | 类型 | 作用 | 谁写入 |
|---|---|---|---|
| `input_form` / `quality_ok` / `role_level` | str / bool / str | 输入形态、质量是否通过、权限等级 | **网关（图外注入）** |
| `intent` / `doc_type` / `task_type` | str | 意图（报告解读/用药咨询/知识问答）、单据类型、任务类型 | ② 分诊 |
| `raw_extract` / `extract_confidence` / `ocr_fallback` | dict | 模板抽取原始结果、字段级置信度、是否走 OCR 兜底 | ③ 图文理解 |
| `fields[]` | list | `items[{name, std, value, unit, ref_range, ref_range_source, flag}]` | ④ IR 归一 |
| `critical_verified` / `critical_confirmed` | bool | 危急值是否已复核（④ 二次 OCR + 单位/量级校验）、是否已人工确认 | ④ / ⑩ 人工节点 |
| `dx[]` / `meds[]` / `missing[]` | list | `dx{icd}`、`meds{name, dose, freq}`、缺失与"待确认"项 | ④ IR 归一 |
| `budget` | dict | `{retrieve_left: 3, rewrite_left: 2, llm_left: N, triage_retry: 0}` | 网关初始化，guardrails 扣减 |
| `evidence[]` | list | `{chunk_id, source_file, page, section, score, snippet, index_version}` | ⑤ 检索 |
| `citation_map` | dict | `{version, no → chunk_id}`，**每次证据集变化即升版** | ⑤ 检索 |
| `hypotheses[]` | list | `{claim, conclusion, confidence, support_evidence[], missing_evidence[]}` | ⑥ 推理 |
| `claims[]` | list | `{claim_id, section, text, cites[]}`，报告的最小可校验单元 | ⑦ 报告 |
| `verification` | dict | `per_claim[]`、`unsupported_claims[]`、`missing_evidence[]`、`contraindication_hits[]`、`degraded[]` | ⑧ 校验 |
| `confidence` | dict | `{extract, support, verify}` 三因子 + `total` | ⑧ 校验 |
| `exit` / `need_human` / `human_reason` | str / bool / str | `reject` / `human_review` / `report` 与原因码 | ⑧ 出口路由 |

`evidence`、`hypotheses`、`claims`、`missing`、`degraded` 必须用 reducer（`operator.add`）声明为"合并而非覆盖"，否则补检索回来会把上一轮证据冲掉。

**约束意义**：节点能拿到的信息被 schema 框死。③ 拿不到 `evidence`（还没检索），⑦ 必须依赖 `claims` 与 `citation_map`（schema 必填）。数据流方向由图结构强制，而不是靠开发者自觉。

### M2 Node 定义 —— 每个节点是「状态 → 状态增量」的纯函数

```
② triage    : state → {intent, doc_type, task_type}         （低命中率时可自环重分诊 1 次）
③ doc       : state → {raw_extract, extract_confidence, ocr_fallback, missing}   （多图 map-reduce 子图）
④ ir        : state → {fields, dx, meds, missing}
⑤ retrieve  : state → {evidence, citation_map}              （读 fields + hypotheses.missing_evidence）
⑥ reason    : state → {hypotheses}                          （读 evidence；产出新的 missing_evidence）
⑦ report    : state → {claims, report}                      （读 evidence + hypotheses + citation_map）
⑧ verify    : state → {verification, confidence, exit, need_human}
```

**约束意义**：

- 每个节点不知道自己会被谁调用、调用后去哪——跳转逻辑全部交给边，节点本身无副作用。
- 天然可单测：④ 只要给一份 `raw_extract` 就能验证"参考区间以单据为准"的打标是否正确，不用跑整张图。
- 失败可定位：哪个字段错了，就知道是哪个节点的问题。

### M3 Edge —— 三种通道，把“自由跳转”变成“固定通道”

| 边类型 | 语义 | 本项目用法 |
|---|---|---|
| 普通边 | 无条件跳转 | ②→③→④→⑤→⑥→⑦→⑧（知识问答旁路除外） |
| 条件边 | 按 router 返回值选下一跳 | ②自环、②→⑤、⑥→⑤、⑧→⑤、⑧→⑦、⑧→出口 |
| 入口/终止 | 边界 | `START → ②`、出口 → `END` |

三条通道之外，还有两类特殊边：

- **自环**：② 抽检命中率低于阈值 → 回 ② 重分诊，`triage_retry ≤ 1`，防止"分诊错 → 抽取全 miss → 转人工"的静默级联。
- **快路径（旁路）**：不是新边类型，是条件边的一种，但走法跨节点：`intent=知识问答` 时 ②→⑤（跳过 ③④）。危急值**没有**跨节点旁路——它仍是 ⑤→⑥ 的普通边，只把 ⑥ 的运行模式切到单轮，并在出口强制人工确认（详见 §4.9）。

刻意**不存在**的边：

- ⑥ 不能回 ③（重读图会让抽取结果前后不一致，且纯烧钱）。
- ⑦ 不能回 ⑤（补证据必须经 ⑧ 的 claim 级缺口判断，否则报告节点会自己乱查）。
- 没有 `⑧ → END` 直连，出口必须过 `router_exit`。

### M4 条件路由函数 —— 把 LLM 的判断收窄成「有限枚举」

```
router_triage(state):
    if state.intent == "knowledge_qa":          return "retrieve"     # 无图，跳过 ③④
    if state.extract_hit_rate < MIN_HIT and state.budget["triage_retry"] < 1:
        return "retriage"                        # 分诊可疑 → 自环一次
    return "extract"
mapping = {"retrieve": retrieve_node, "retriage": triage_node, "extract": doc_node}

# ⑤ → ⑥ 是普通边：危急值不跳过推理，只把 ⑥ 的运行模式设为单轮
#   critical_verified → ⑥ mode="single_pass"（不做多轮补检索）；出口强制人工确认

router_reason(state):
    if state.hypotheses.missing_evidence and state.budget["retrieve_left"] > 0:
        return "retrieve"
    return "report"
mapping = {"retrieve": retrieve_node, "report": report_node}

router_verify(state):
    if state.verification["unsupported_claims"]:
        if state.verification["missing_evidence"]:
            if state.budget["retrieve_left"] > 0:
                return "retrieve"                # 缺口可被检索满足 → 回灌检索
            return "exit"                        # 缺口补不了：重写变不出证据，直接出口
        if state.budget["rewrite_left"] > 0:
            return "rewrite"                     # 纯表述问题 → 打回重写
    return "exit"                                # 通过或预算用尽 → 出口
mapping = {"retrieve": retrieve_node, "rewrite": report_node, "exit": exit_router}

router_exit(state):
    if not state.evidence or state.verification["support_ratio"] == 0:
        return "reject"                          # 无依据 → 拒答
    if state.critical_verified and not state.critical_confirmed:
        return "human_review"                    # 危急值 → 强制人工确认后才出报告
    if state.extract_confidence["overall"] < MID:
        return "human_review"                    # 抽取都不可信，后面的自洽不算数
    if state.confidence["total"] < HIGH or state.need_human:
        return "human_review"                    # 中低置信 → 人工
    return "done"                                # 高置信 → 出报告
mapping = {"reject": reject_node, "human_review": human_review_node, "done": END}
```

**约束意义**：LLM 只输出结构化信号（缺哪些证据、每条 claim 是否被支撑），路由权在 router 函数（规则代码）手里。候选目标被 mapping 穷举，返回非法 key 直接报错。

特别注意 `router_verify` 的顺序：**先判缺口能不能补，再判能不能重写**。首版把重写放在唯一选择上，导致"证据里根本没有这条"时白烧两轮重写，最后仍转人工。

### M5 预算与终止 —— 双循环共用一个钱包

首版的两个环各自计数，最坏叠加 3×2=6 次生成。本版改为**共享预算对象**，所有回退消耗同一个钱包：

```
budget = {retrieve_left: 3, rewrite_left: 2, llm_left: 12, triage_retry: 0}

扣减规则：
  ⑥ 内层 MCP 单点补查   → retrieve_left -= 1
  ⑧ 缺口回灌 ⑤          → retrieve_left -= 1
  ⑧ 打回 ⑦ 重写         → rewrite_left  -= 1
  任一 LLM / VLM 调用    → llm_left     -= 1（兜底上限，防单节点内部跑飞）
  ② 重分诊              → triage_retry += 1（上限 1）

终止：
  budget 任一为 0 → 对应条件边强制走向出口，不抛异常
  recursion_limit = 20（全局兜底，超过直接抛异常终止）
```

**三条纪律**：

1. 预算只由 `guardrails.py` 扣减，业务节点不算账。
2. 内层 ReAct 的每次补查也要扣 `retrieve_left`，否则"外层节点级检索 + 内层工具级检索"会双层失控。
3. 预算耗尽不是异常，是**正常出口**：带着 `missing_evidence` 进 ⑧，由出口路由决定拒答还是转人工。

**约束意义**：成本与延迟有硬上界。最坏路径节点执行次数 ≈ `7 + retrieve_left + rewrite_left`，`llm_left` 再兜一层。

### M6 异常分层 —— 不是所有异常都该转人工

首版"任一节点异常直接转人工"会把 429、超时、连接抖动全变成人工工单，人工队列会被打爆。本版分三层：

| 层级 | 判定 | 处理 | 是否消耗业务预算 |
|---|---|---|---|
| 可重试 | 超时 / 限流 / 5xx / 连接重置 | 指数退避重试 ≤3 次，幂等键去重 | 否 |
| 可降级但不猜测 | rerank 超时、单个 OCR 分片失败、单路 query 改写失败 | 用等价信息继续（融合分数 / 剩余分片），写 `degraded[]`，报告脚注标注 | 否 |
| 不可恢复 | 图片不可读、Schema 校验失败、检索为空、抽取全 miss | 直接进 ⑧→`human_review`，带原因码与优先级（危急值最高） | — |

**没有**"用模型记忆补一个答案""返回上一次缓存结果"这类分支。降级只降"信息获取方式"，不降"有没有证据"这条底线。

## 3. 整张图拓扑

```
   [① 网关层 · 图外]  鉴权/分级权限 · 脱敏 · 形态识别 · 质量检测 · R1/R2/R3 异常分层
                                  │
                               START
                                  ▼
                       ┌────────────────────┐
                  ┌───▶│ ② 路由分诊         │  意图 + 单据类型 → 模板与链路
                  │    └─────────┬──────────┘
                  │ 自检不过 ×1   │
                  └──────────────┤
                                 ├──────────────▶ ⑤（知识问答旁路：跳过 ③④）
                                 ▼
                       ┌────────────────────┐
                       │ ③ 图文理解（子图）  │  VLM 多图 map-reduce / OCR 兜底
                       └─────────┬──────────┘
                                 ▼
                       ┌────────────────────┐
                       │ ④ IR 归一          │  术语归一 + 区间打标 + 危急值复核
                       └─────────┬──────────┘
                                 ▼
                       ┌────────────────────┐
             ┌────────▶│ ⑤ 首轮批量检索      │  改写 → 过滤 → 双路召回 → 精排
             │         └─────────┬──────────┘
             │                   │ 危急值已复核 → ⑥ 只跑单轮（不跳推理）
             │                   ▼
             │         ┌────────────────────┐
             │         │ ⑥ ReAct 推理       │  内层仅单点补查，扣同一钱包
             │         └─────────┬──────────┘
             │                   │
             │   补检索 ≤3        │
             └───────────────────┤
                                 ▼
                       ┌────────────────────┐
                       │ ⑦ 报告（claim 化）  │  三段式 + 逐 claim 引用（带版本）
                       └─────────┬──────────┘
                                 │    ▲ 重写 ≤2
                                 ▼    │
                       ┌────────────────────┐
                       │ ⑧ 校验 + 出口路由   │  claim 级缺口 / 三因子置信度
                       └─────────┬──────────┘
                                 │
              ┌──────────────────┼──────────────────┐
        无依据│            中低置信│             高置信│
              ▼                  ▼                  ▼
        ┌──────────┐      ┌────────────┐      ┌──────────┐
        │ 拒答      │      │ ⑩ 转人工    │      │ END      │
        └──────────┘      └────────────┘      └──────────┘
```

关键约束点：

- **②→③→④→⑤→⑥→⑦ 无条件顺序**（知识问答旁路除外），不允许跳过检索直接出报告，也不允许跳过推理直接出结论。
- **⑥ 只能回 ⑤**，不能回 ③。
- **⑧ 可回 ⑤ 也可回 ⑦**，但两者共用一个 `retrieve_left / rewrite_left` 钱包，且判定顺序是"先补证据、再改表述"。
- **危急值走快通道，但走的是"复核 + 单轮 + 人工确认"，不是"跳过推理"**（详见 §4.9）。
- **出口唯一**：所有路径最终经 `router_exit`，三路互斥且穷举。

## 4. 关键工程实现点

### 4.1 多图与长图：③ 是子图，不是单次调用
一份检验单常是 2~3 张照片。③ 内部按图分片并行抽取，再按 `doc_id` 合并，字段冲突（同一指标出现两次）按"后页覆盖前页 + 记 `conflict`"，合并后再进 ④。子图复用同一套 `budget.llm_left`，不额外开钱包。

### 4.2 参考区间以单据为准
`fields.items.ref_range` 必须优先取单据上印的区间，`ref_range_source=doc`；只有单据没印时才用词典区间，标 `dict` 并在报告脚注提示"参考区间取自标准词典"。不同医院、不同方法学区间不同，用错区间会把正常值误判为异常——这是事故级错误。

### 4.3 claim 化与引用版本
报告不再是"每句挂引用"（会把报告写成证据拼接），而是先产出 `claims[]`（指标解读 / 综合建议 / 禁忌提示三段的断言单元），每条 claim 挂 `cites[]`。`citation_map` 带版本号，证据集每次变化（补检索、重写）就升版，旧引用不会指向新证据。校验对 claim 做，不对句子做。

### 4.4 三因子置信度
`confidence = {extract: min(字段置信度), support: 被支撑 claim 占比, verify: 校验通过率}`，`total` 由标注集标定的权重加权。HIGH / MID 两档阈值跑 ROC 取工作点，优化目标是**漏放率**而非准确率——放行一条无据结论的代价远高于多转一次人工。

### 4.5 多轮与人工：checkpointer + interrupt 幂等
compile 时挂 checkpointer（内存 / Redis / PostgreSQL），每次节点执行后落快照，`thread_id` 区分会话，追问不用重跑抽取与检索。`human_review` 用 `interrupt()` 挂起，resume 必须带幂等键（`reviewer_id + decision + state_version`），否则重复点击会让图重复推进。

### 4.6 状态存储合规
state 里含 `raw_extract`（姓名、住院号、手机号）。落 Redis/PG 必须字段级加密 + TTL + 调阅审计；日志与 trace 只存字段名与哈希，不存原文。这条不满足，整套设计在院内过不了合规。

### 4.7 可观测与回放
每个节点包一层 span（`trace_id` + 节点名 + 耗时 + 预算余量 + 关键字段摘要）。两个必须可回放的链路：**claim → 证据 → 页码**（溯源）、**转人工原因码 → 卡在哪个节点**（优化依据）。

### 4.8 幂等与缓存
VLM / 检索 / LLM 调用带缓存键：`图片哈希`、`query 哈希 + 索引版本`、`IR 哈希 + 模板版本 + prompt 版本`。同一张单复诊解读直接命中缓存；索引或模板升版会让缓存自动失效。

### 4.9 危急值：复核、但不跳过推理

危急值是最容易出事的地方，恰恰最需要推理来判断真假。所以这条快通道**不加旁路边，只做三件事**：

| 层 | 位置 | 做什么 |
|---|---|---|
| 上游复核 | ④ IR 归一 | 命中危急值阈值后不回写 `flag` 就完事，追加复核：原图二次 OCR 对齐数字、单位一致性（`mg/dL` vs `mmol/L`）、量级合理性（HGB 7 g/L 明显是位数错）→ 通过才置 `critical_verified=True`，失败置 `missing` 并标记待确认 |
| 单轮推理 | ⑤ → ⑥ 普通边 | `critical_verified` 为真时 ⑥ 以 `mode="single_pass"` 运行：不发起多轮补检索、不追加假设，但仍要给出结论、证据引用与"是否与同组指标自洽"的判断。**跳过的是循环，不是判断** |
| 强制人工 | ⑧ → `router_exit` | `critical_verified and not critical_confirmed` → 必走 `human_review`，报告先落草稿、不对患者可见，由专业人员确认后才放行 |

这样"快"体现在两处：不等多轮推理（省 2~3 次 LLM 调用）、不等校验重写循环（单轮结论直接进校验）。而"误报责任"落在人工确认那一步，系统不承担"模板直出"的风险。

此时若 ⑥ 判定"复测不一致 / 与临床不符 / 与同组指标矛盾"，`critical_verified` 可以被翻成 `False` 并写入 `missing`，走正常的"补证据 → 再校验"路径——**推理节点保留推翻上游结论的权力**，这是它不能被跳过的根本原因。

## 5. 与首版九节点方案的差异

| 变化 | 原因 |
|---|---|
| 预检下沉为网关层（图外） | 确定性代码不该占图节点与 LLM 预算，也不该产生无意义状态快照 |
| 闸门并入 ⑧ 末端作为出口路由 | 阈值比较是纯函数，不配单独节点；出口逻辑集中在一处更不易漏 |
| 新增「⑧ → ⑤」缺口回灌边 | 首版只能重写，而"证据里没有"重写再多轮也补不出来 |
| 补检索 / 重写共享 `budget` | 首版双环独立计数，最坏 3×2 叠加；共享钱包让上界可算 |
| 新增知识问答旁路 + 危急值快通道 | 知识问答无图却跑完全链路是纯浪费；但危急值不能靠跳推理提速——改为"④ 复核 + ⑥ 单轮 + 出口强制人工" |
| 增设 ① 网关层（图外） | 与图内节点编号解耦：① 是确定性预检，②–⑧ 是 LLM / 检索节点，降级策略用 R1/R2/R3 单独编号，避免同一张图上出现两套 ①②③ |
| 异常分三层 | 首版一刀切转人工会被 429 / 超时打爆人工队列 |
| 报告改为 claim 化 + 引用版本 | 句级强制引用损害可读性，且引用编号在补检索后失效 |
| 置信度拆三因子 | 单一 `confidence` 无法解释、无法标定、无法调参 |
| ② 增加一次自环重分诊 | 分诊错会静默级联到抽取全 miss，必须在源头拦住 |
| 参考区间标 `ref_range_source` | 院内区间与词典区间不同，用错即误判 |

## 6. 为什么这套实现能“约束住” ReAct

| 纯 ReAct 的自由度 | 显式图约束后 |
|---|---|
| 任意选工具 | 工具调用被封在 ⑥ 内部，外层不可见，且扣同一个 `retrieve_left` |
| 任意决定下一步节点 | 只有已声明的边存在；条件边候选目标在 `routers.py` 穷举 |
| 可无限循环 | 共享 `budget` + `recursion_limit`，且"预算耗尽 = 正常出口"不是异常 |
| 出错难以定位 | 每节点纯函数 + 状态快照 + 预算余量可回放 |
| 幻觉直接输出 | ⑧ claim 级校验 + 出口三路，无支撑 claim 不入报告 |
| 危急值误报直接对外 | ④ 二次复核置 `critical_verified`，⑥ 单轮仍需给结论，⑧ 出口强制人工确认后才可见 |
| 出事就“编一个” | 异常分层里唯一不含"生成"的那层才转人工，降级只降获取方式 |
| 多轮要从头来 | checkpointer 按 `thread_id` 恢复 |

一句话：

> **用 State 框住数据流（fields / evidence / hypotheses / claims / verification），用 Node 框住处理逻辑，用共享 budget 框住成本，用 ⑧ 的 claim 级缺口把"补证据"和"改表述"分开，用出口路由兜住安全底线。** ReAct 的推理能力保留在 ⑥ 内部，行动自由被收进一条预定义、可审计的轨道。

> 配套状态图：[00-工作流状态图.svg](00-工作流状态图.svg)
