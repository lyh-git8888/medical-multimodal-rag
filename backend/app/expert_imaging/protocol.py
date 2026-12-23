"""影像专家模型接入协议：一个模型 = 一个 Adapter。

三条硬边界（写在这里，让实现者第一眼看到）：
1. **只翻译，不判读**：不做良恶性 / 诊断性判断，`Finding.sign` 只描述征象；
2. **不重试、不兜底**：超时或报错直接返回 `status=failed`，由 `run_experts` 统一收口，
   绝不返回"猜出来的结果"——医学场景里错误结果比没有结果更危险；
3. **不碰 State**：Adapter 只产出 `FindingReport`，不写 hypotheses、不调检索、
   不改 `raw_extract`。一旦允许它写结论，⑥ 与 ⑧ 的分层就失效了。

为什么用 Protocol 而不是抽象基类：
厂商 / 院内的模型往往有现成 SDK 类，只要结构上满足这几个属性就能注册，
不必为了接入去继承我们的基类，也不用改他们的代码。

外部厂商模型怎么调（MCP / HTTP / 本地 SDK）由各 Adapter 自己决定：
协议只约定"进来的是 ExamRef、出去的是 FindingReport"，
通信方式不是契约的一部分。
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.expert_imaging.contract import ExamRef, FindingReport


@runtime_checkable
class ImagingExpert(Protocol):
    """一个影像专家模型。实现 `infer()` 即可被注册表接纳。"""

    name: str  # 唯一标识，如 "lung_nodule_detector"
    version: str  # 模型版本，会写进 FindingReport 供溯源
    modality: list[str]  # 支持模态，如 ["CT"]；空列表 = 不限模态
    body_part: list[str]  # 支持部位，如 ["chest"]；空列表 = 不限部位

    async def infer(self, exam_ref: ExamRef) -> FindingReport: ...


__all__ = ["ImagingExpert"]
