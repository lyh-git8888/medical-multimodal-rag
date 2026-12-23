"""离线 stub 适配器：不接任何模型，但完整走通契约与注册表。

用途有两个：
1. **测试**：CI 里没有院内模型，也不该访问外网；
2. **演示**：证明「新增一个模态只需要写一个 Adapter，主链路零改动」。

它刻意返回固定值、不读任何文件：结果可复现，不会因为换了张图就变。
真模型接入时照抄这个类，把 `infer()` 换成实际调用（MCP / HTTP / 本地 SDK 都行）。
"""

from __future__ import annotations

from app.expert_imaging.contract import ExamRef, ExpertStatus, Finding, FindingReport, Measure


class StubImagingExpert:
    """结构上满足 `ImagingExpert` Protocol，无需继承任何基类。"""

    name = "stub_ct"
    version = "stub-0.0.1"
    modality = ["CT"]  # 只在模态匹配时被调用
    body_part: list[str] = []  # 空 = 不限部位

    async def infer(self, exam_ref: ExamRef) -> FindingReport:
        return FindingReport(
            exam_ref=exam_ref.ref,
            modality=exam_ref.modality,
            body_part=exam_ref.body_part,
            model_name=self.name,
            model_version=self.version,
            findings=[
                Finding(
                    sign="stub_nodule",
                    location_text="（模拟）右肺上叶",
                    measure=Measure(value=8.2),
                    confidence=0.8,
                    evidence_image=exam_ref.ref,
                )
            ],
            status=ExpertStatus.OK,
            latency_ms=0,
        )


__all__ = ["StubImagingExpert"]
