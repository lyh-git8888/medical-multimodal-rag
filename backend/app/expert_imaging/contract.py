"""影像专家模型的统一输出契约：「结构化所见」。

为什么单独一份契约：
1. 各家影像模型的输出形态完全不同（只给 mask、给 bbox + score、只给一段结论文本、
   只给分级标签），Adapter 负责翻译成这里的结构，下游只认结构、不认模型；
2. 必须带 `model_name` + `model_version`：同一份检查隔半年重跑结果不同，
   要能区分「换了模型」还是「数据变了」——这是责任边界；
3. 契约里**没有**任何「诊断 / 良恶性 / 建议」字段：判读留给 ⑥ 推理与 ⑧ 校验，
   这一层只描述征象。字段一旦允许写结论，分层就失效了。

与 ③ 通用抽取（`raw_extract.items` / `findings`）的关系：
专家通道产出的是「专有模态的征象」（结节、骨折线、渗出影等），
与 VLM 抄录的报告文字并列存放，同样进入 ④ IR 与 ⑥ 推理，
但保留自己的 model/version/status，⑧ 溯源时能说清「这条是谁说的」。
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import Field

from app.core.schemas import StrictModel


class ExpertStatus(str, Enum):
    """调用结果状态。静默失败比报错更危险，所以失败必须表达出来。"""

    OK = "ok"
    DEGRADED = "degraded"  # 部分字段缺失 / 单位换算可疑，结果可用但已标注
    FAILED = "failed"  # 超时或报错，该条结果不可用，错误原因见 error


class Measure(StrictModel):
    """度量。单位强制 mm：接入影像模型时最常见的坑就是 cm/mm/m 混用。"""

    value: float
    unit: Literal["mm", "ml", "hu", "mm2"] = "mm"


class Finding(StrictModel):
    """单条征象。只描述"看到了什么"，不描述"这意味着什么"。"""

    sign: str  # 征象名，如 nodule / fracture_line
    location_text: str = ""  # 部位的自然语言描述，如「右肺上叶」
    location_type: Literal["text", "bbox", "mask"] = "text"
    location_value: str = ""  # bbox 坐标串 / mask 引用；无坐标时留空
    measure: Measure | None = None
    confidence: float | None = Field(None, ge=0.0, le=1.0)  # 模型不返回概率就填 null，禁止编造
    evidence_image: str = ""  # 对应哪张上传图（trace_id/文件名）


class ExamRef(StrictModel):
    """一次检查的引用。当前形态是指向本地图片的引用，不假设一定有 DICOM 序列。"""

    ref: str  # trace_id/文件名，与 ③ 的 image_ref 同一套引用
    modality: str = ""  # CT / MRI / DR / US / PATH，空 = 未指定
    body_part: str = ""  # chest / head / abdomen，空 = 未指定


class FindingReport(StrictModel):
    """一个模型对一次检查的完整输出。`status != ok` 时 `findings` 可能为空。"""

    exam_ref: str
    modality: str = ""
    body_part: str = ""
    model_name: str = Field(min_length=1)
    model_version: str = ""
    findings: list[Finding] = Field(default_factory=list)
    status: ExpertStatus = ExpertStatus.OK
    latency_ms: int = Field(0, ge=0)
    error: str = ""  # status=failed 时的原因摘要，便于 ⑧ 溯源


__all__ = ["ExamRef", "ExpertStatus", "Finding", "FindingReport", "Measure"]
