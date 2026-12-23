"""LangGraph State 契约：节点之间唯一的数据通道。

设计要点：
1. **字段即权限**：③ 拿不到 `evidence`（还没检索），⑦ 必须依赖 `claims` 与 `citation_map`——
   数据流方向由图结构强制，而不是靠开发者自觉；
2. **累积字段用 reducer**：`evidence / hypotheses / claims / missing / degraded / node_visits`
   声明为「合并而非覆盖」，否则补检索回来会把上一轮证据冲掉；
3. **缺省即合法**：`total=False`，节点只返回自己负责的增量键，其余保持不变；
4. **不放业务逻辑**：这里只有类型与初始化，校验逻辑在节点出入口的 Pydantic 模型里。

与 app/core/schemas.py 的分工：那边是可校验的数据结构（IR、Claim、Verification 等），
这边是图运行的容器（含 budget、exit、trace 这些流程字段）。
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from app.core.config import get_settings
from app.core.schemas import (
    Claim,
    Confidence,
    Evidence,
    ExitDecision,
    Hypothesis,
    IRBundle,
    Verification,
)

JsonDict = dict[str, Any]


def merge_unique(left: list[str] | None, right: list[str] | None) -> list[str]:
    """去重合并（保序）。

    用于 `missing`：同一缺口可能被 ⑥ 与 ⑧ 各提一次，
    不去重会让 `router_verify` 反复对同一个缺口扣预算。
    """
    if not right:
        return list(left or [])
    if not left:
        return list(dict.fromkeys(right))
    return list(dict.fromkeys([*left, *right]))


class AgentState(TypedDict, total=False):
    """图内共享状态。

    命名与文档 03 §2 的 State 表一一对应，便于对照审查。
    """

    # ---------- 网关注入（图外产生） ----------
    trace_id: str
    input_form: str          # photo / text / voice
    quality_ok: bool
    role_level: str          # 分级权限等级，决定报告可见字段
    budget: dict[str, int]   # {retrieve_left, rewrite_left, llm_left, triage_retry}

    # ---------- ② 分诊 ----------
    question: str            # 用户原始提问（已脱敏），旁路 A 的知识问答也用它检索
    intent: str              # report_interpret / medication_consult / knowledge_qa
    doc_type: str            # imaging_report / lab_report / ...
    task_type: str           # 由 (intent, doc_type) 推导的下游链路标识

    # ---------- ③ 图文理解 ----------
    image_refs: list[str]    # 上传图片的本地路径（脱敏后的引用，不含原始字节）
    raw_extract: JsonDict    # 模板抽取原始结果（已过 privacy 脱敏）
    extract_confidence: dict[str, float]  # 字段级置信度
    ocr_fallback: bool       # 是否走了 OCR 兜底
    extract_hit_rate: float  # 必填字段命中率，供 ② 自环重分诊判断

    # ---------- ③a 影像专家通道（默认关闭，见 expert_imaging 包） ----------
    exam_refs: list[JsonDict]        # 检查引用 + 模态：由网关注入，③ 交给专家模型
    expert_findings: list[JsonDict]  # 专家模型产出的「结构化所见」（含 model/version/status）
    # 注意：`expert_findings` 用覆盖而非累积——③ 是唯一写者，
    # 重分诊会再跑一次 ③，累积会让同一份征象被重复计数。

    # ---------- ④ IR 归一 ----------
    ir: IRBundle             # 统一中间表示（items / dx / meds / missing）
    fields: Annotated[list[JsonDict], operator.add]  # 扁平指标视图，便于审计与前端表格
    dx: list[JsonDict]
    meds: list[JsonDict]
    missing: Annotated[list[str], merge_unique]      # 缺失项，去重累积
    critical_verified: bool  # 危急值是否已复核（原图二次 OCR + 单位/量级一致性）
    critical_confirmed: bool # 危急值是否已人工确认（出口强制人工的依据）

    # ---------- ⑤ 检索 ----------
    evidence: Annotated[list[Evidence], operator.add]
    citation_map: dict[str, Any]  # {version, mapping}; 证据集变化即升版

    # ---------- ⑥ 推理 ----------
    hypotheses: Annotated[list[Hypothesis], operator.add]
    reason_mode: str         # "multi_pass" / "single_pass"（危急值只跑单轮）

    # ---------- ⑦ 报告 ----------
    claims: Annotated[list[Claim], operator.add]
    report: JsonDict         # {sections: [...], footnotes: [...]}

    # ---------- ⑧ 校验与出口 ----------
    verification: Verification
    confidence: Confidence
    exit: ExitDecision
    need_human: bool
    human_reason: str

    # ---------- 横切 ----------
    degraded: Annotated[list[JsonDict], operator.add]   # R2 降级留痕
    node_visits: Annotated[list[str], operator.add]     # 节点轨迹，返回给前端展示
    history: Annotated[list[JsonDict], operator.add]    # 多轮对话历史（用药咨询追问）


def initial_state(
    *,
    trace_id: str,
    question: str = "",
    input_form: str = "text",
    role_level: str = "doctor",
    image_refs: list[str] | None = None,
    exam_refs: list[JsonDict] | None = None,
    history: list[JsonDict] | None = None,
) -> AgentState:
    """构造初始 State。预算与版本号一律来自配置，不在节点里硬编码。"""
    settings = get_settings()
    return AgentState(
        trace_id=trace_id,
        question=question,
        input_form=input_form,
        quality_ok=True,
        role_level=role_level,
        budget=dict(settings.budget_defaults),
        image_refs=image_refs or [],
        exam_refs=exam_refs or [],
        expert_findings=[],
        missing=[],
        fields=[],
        evidence=[],
        hypotheses=[],
        claims=[],
        degraded=[],
        node_visits=[],
        history=history or [],
        # 证据编号从 1 开始计数；每轮证据集变化由 ⑤ 升版
        citation_map={"version": 1, "mapping": {}},
        critical_verified=False,
        critical_confirmed=False,
        reason_mode="multi_pass",
    )


# 累积字段清单：写 reducer 测试与静态检查时以此为准
ACCUMULATING_FIELDS = ("fields", "missing", "evidence", "hypotheses", "claims", "degraded", "node_visits", "history")


__all__ = ["AgentState", "JsonDict", "initial_state", "merge_unique", "ACCUMULATING_FIELDS"]
