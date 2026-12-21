"""通用数据模型：IR、证据、claim、校验结果、出口。

与 agent/state.py 的分工：
- 这里定义**结构本身**（Pydantic 模型 + 枚举），可被 API、节点、脚本共同引用；
- state.py 只负责把它们拼成 LangGraph 的 State，并声明哪些字段用 reducer 合并。

四个不变量写在校验器里，不靠调用方自觉：
1. `Claim.cites` 不能为空——无引用的断言不允许存在；
2. `ref_range.low <= high`，且危急值时 `critical_verified` 必须显式给出结论；
3. `Confidence` 三因子在 [0,1]，`total` 由权重加权后再校验；
4. `Budget` 任何一项不得为负——预算扣到 0 是正常出口，扣成负数是 bug。
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


# --------------------------------------------------------------------------
# 枚举
# --------------------------------------------------------------------------
class Intent(str, Enum):
    """② 分诊识别的意图。知识问答走旁路 A（②→⑤）。"""

    REPORT_INTERPRET = "report_interpret"      # 报告解读（有图）
    MEDICATION_CONSULT = "medication_consult"  # 用药咨询（可能无图）
    KNOWLEDGE_QA = "knowledge_qa"              # 纯知识问答 → 跳过 ③④


class DocType(str, Enum):
    IMAGING_REPORT = "imaging_report"  # 影像报告单
    LAB_REPORT = "lab_report"          # 检验单
    MEDICAL_RECORD = "medical_record"  # 病历
    DISCHARGE = "discharge"            # 出院小结
    PRESCRIPTION = "prescription"      # 处方笺
    DRUG_PACKAGE = "drug_package"      # 药盒 / 说明书
    UNKNOWN = "unknown"


class InputForm(str, Enum):
    PHOTO = "photo"
    TEXT = "text"
    VOICE = "voice"  # 经 ASR 转文本后进入链路


class Flag(str, Enum):
    """异常打标。`CRITICAL` 会触发 ④ 复核与出口强制人工确认。"""

    HIGH = "high"
    LOW = "low"
    CRITICAL = "critical"
    NORMAL = "normal"
    UNKNOWN = "unknown"  # 无参考区间或非数值结果，不做判断


class RefRangeSource(str, Enum):
    DOC = "doc"    # 单据上印的区间（优先）
    DICT = "dict"  # 标准词典兜底，报告需脚注提示
    NONE = "none"


class Section(str, Enum):
    """报告三段式。"""

    FINDING = "finding"                # 指标 / 所见解读
    ADVICE = "advice"                  # 综合建议
    CONTRAINDICATION = "contraindication"  # 禁忌提示


class ExitKind(str, Enum):
    REJECT = "reject"              # 无依据 → 拒答
    HUMAN_REVIEW = "human_review"  # 中低置信 / 危急值未确认 / R3
    REPORT = "report"              # 高置信 → 出报告


class Severity(str, Enum):
    LOW = "low"
    MID = "mid"
    HIGH = "high"  # 人工队列排序用，危急值取 HIGH


# --------------------------------------------------------------------------
# 基础模型
# --------------------------------------------------------------------------
class StrictModel(BaseModel):
    """核心结构统一严格模式：多传字段即报错，防止拼写错误静默丢数据。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class RefRange(StrictModel):
    """参考区间。来源优先级：单据 > 词典；两者都没有则不做异常判断。"""

    low: float | None = None
    high: float | None = None
    raw: str = ""  # 单据原文，如 "130–175"
    source: RefRangeSource = RefRangeSource.NONE

    @model_validator(mode="after")
    def _check_bound(self) -> "RefRange":
        if self.low is not None and self.high is not None and self.low > self.high:
            raise ValueError(f"参考区间下界 {self.low} 大于上界 {self.high}")
        if (self.low is None) != (self.high is None) and self.source is not RefRangeSource.NONE:
            # 单侧区间（如 "<5.0"）允许只给一侧，但必须来自单据原文
            if not self.raw:
                raise ValueError("单侧参考区间必须保留原文 raw")
        return self


class LabItem(StrictModel):
    """一条检验 / 检查指标。定性结果（阴性 / 阳性）走 value_text，不做数值比较。"""

    name: str                      # 单据原名
    std: str | None = None         # 标准名（术语归一后）
    value: float | None = None
    value_text: str | None = None  # 定性结果
    unit: str | None = None
    ref_range: RefRange = Field(default_factory=RefRange)
    flag: Flag = Flag.UNKNOWN
    # 危急值是否已复核：None = 未命中危急值；False = 命中但复核失败（需人工）
    critical_verified: bool | None = None
    confidence: float = Field(1.0, ge=0.0, le=1.0)
    missing_reason: str | None = None

    @model_validator(mode="after")
    def _check_value(self) -> "LabItem":
        if self.value is None and not self.value_text and not self.missing_reason:
            raise ValueError(f"指标 {self.name} 既无数值也无定性结果，必须标注 missing_reason")
        if self.flag is Flag.CRITICAL and self.critical_verified is None:
            raise ValueError(f"指标 {self.name} 标记为危急值，必须给出 critical_verified")
        return self


class Diagnosis(StrictModel):
    name: str
    icd: str | None = None  # 未归一命中时留空并进 missing，不硬造编码
    confidence: float = Field(1.0, ge=0.0, le=1.0)


class Medication(StrictModel):
    name: str
    generic: str | None = None  # 通用名
    dose: str | None = None
    freq: str | None = None
    route: str | None = None


class IRBundle(StrictModel):
    """④ 归一后的统一中间表示。⑤⑥⑦ 只认它，不认原始抽取结果。"""

    items: list[LabItem] = Field(default_factory=list)
    dx: list[Diagnosis] = Field(default_factory=list)
    meds: list[Medication] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    critical_verified: bool = False  # 本单是否存在「已复核通过」的危急值

    @property
    def has_critical(self) -> bool:
        return any(item.flag is Flag.CRITICAL for item in self.items)


class Evidence(StrictModel):
    """⑤ 检索产出的一条证据。页码与章节是溯源的最小单位。"""

    chunk_id: str
    source_file: str
    page: int | None = None
    section: str = ""
    score: float = 0.0
    snippet: str = ""
    index_version: str = ""


class CitationMap(StrictModel):
    """引用编号 → chunk_id。证据集每变一次就升版，旧编号自动失效。"""

    version: int = 1
    mapping: dict[str, str] = Field(default_factory=dict)  # "1" -> chunk_id

    def add(self, chunk_ids: list[str]) -> dict[str, str]:
        """按顺序分配编号，返回 编号 → chunk_id 的本次映射。"""
        assigned: dict[str, str] = {}
        for cid in chunk_ids:
            for no, existing in self.mapping.items():
                if existing == cid:
                    assigned[no] = cid
                    break
            else:
                no = str(len(self.mapping) + 1)
                self.mapping[no] = cid
                assigned[no] = cid
        return assigned


class Claim(StrictModel):
    """报告的最小可校验单元。无引用的 claim 不允许存在——这是不变量，不是建议。"""

    claim_id: str
    section: Section
    text: str
    cites: list[str] = Field(default_factory=list)  # 引用编号（对应 CitationMap）

    @model_validator(mode="after")
    def _require_cite(self) -> "Claim":
        # 注意：不能用 field_validator —— 它对 default_factory 生成的空列表不触发校验
        if not self.cites:
            raise ValueError("claim 必须挂至少一条引用；无依据的断言不允许进入报告")
        return self


class Hypothesis(StrictModel):
    """⑥ 推理产出的一条候选结论（可能带着缺口）。"""

    claim: str
    conclusion: str
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    support_evidence: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)


class PerClaimCheck(StrictModel):
    claim_id: str
    supported: bool
    reason: str = ""


class DegradedRecord(StrictModel):
    """R2 降级留痕。报告脚注据此说明「某类信息获取方式降级」。"""

    node: str
    code: str
    layer: str = "R2"
    detail: dict[str, Any] = Field(default_factory=dict)


class Verification(StrictModel):
    """⑧ 校验结果：区分「证据缺口」与「表述问题」，两者回退方向不同。"""

    per_claim: list[PerClaimCheck] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)     # 缺口 → 回灌 ⑤
    contraindication_hits: list[str] = Field(default_factory=list)
    degraded: list[DegradedRecord] = Field(default_factory=list)

    @property
    def support_ratio(self) -> float:
        if not self.per_claim:
            return 0.0
        return sum(1 for c in self.per_claim if c.supported) / len(self.per_claim)

    @property
    def passed(self) -> bool:
        return not self.unsupported_claims


class Confidence(StrictModel):
    """三因子置信度。权重与阈值来自配置，阈值需由评测集标定。

    `extract` 可为 None——知识问答等旁路没有抽取环节，
    此时不参与加权（权重在剩余因子上重新归一），否则 0 分会把好答案拖进人工。
    """

    extract: float | None = Field(default=None, ge=0.0, le=1.0)
    support: float = Field(0.0, ge=0.0, le=1.0)
    verify: float = Field(0.0, ge=0.0, le=1.0)
    total: float | None = Field(default=None, ge=0.0, le=1.0)

    def weighted(self, weights: dict[str, float]) -> float:
        pairs = [
            (value, weights.get(name, 0.0))
            for name, value in (("extract", self.extract), ("support", self.support), ("verify", self.verify))
            if value is not None
        ]
        weight_sum = sum(w for _, w in pairs)
        if weight_sum <= 0:
            return 0.0
        total = sum(v * w for v, w in pairs) / weight_sum
        return round(min(max(total, 0.0), 1.0), 4)


class Budget(StrictModel):
    """共享预算。只由 guardrails.py 扣减；任何一项为 0 都只是「正常出口」的条件。"""

    retrieve_left: int = Field(3, ge=0)
    rewrite_left: int = Field(2, ge=0)
    llm_left: int = Field(12, ge=0)
    triage_retry: int = Field(0, ge=0, le=1)

    def spend_retrieve(self) -> bool:
        if self.retrieve_left <= 0:
            return False
        self.retrieve_left -= 1
        return True

    def spend_rewrite(self) -> bool:
        if self.rewrite_left <= 0:
            return False
        self.rewrite_left -= 1
        return True

    def spend_llm(self) -> bool:
        if self.llm_left <= 0:
            return False
        self.llm_left -= 1
        return True

    @property
    def exhausted(self) -> bool:
        return self.retrieve_left <= 0 and self.rewrite_left <= 0


class ExitDecision(StrictModel):
    """出口判定结果。三路互斥且穷举，由 router_exit 产出。"""

    kind: ExitKind
    reason: str = ""
    need_human: bool = False
    severity: Severity = Severity.LOW

    @model_validator(mode="after")
    def _check(self) -> "ExitDecision":
        if self.kind is ExitKind.HUMAN_REVIEW and not self.need_human:
            raise ValueError("出口为 human_review 时 need_human 必须为 True")
        if self.kind is ExitKind.REPORT and self.need_human:
            raise ValueError("出口为 report 时 need_human 必须为 False")
        return self


__all__ = [
    "Intent", "DocType", "InputForm", "Flag", "RefRangeSource", "Section",
    "ExitKind", "Severity",
    "StrictModel", "RefRange", "LabItem", "Diagnosis", "Medication", "IRBundle",
    "Evidence", "CitationMap", "Claim", "Hypothesis", "PerClaimCheck",
    "DegradedRecord", "Verification", "Confidence", "Budget", "ExitDecision",
]
