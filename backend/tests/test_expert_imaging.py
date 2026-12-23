"""影像专家通道（③a）的行为约定。

这些用例固化的不是"代码能跑"，而是几条安全约束：
1. 默认关闭时一次外部调用都不发；
2. 没配模型不算故障，不污染 degraded；
3. 模型失败 / 超时必须显式表达（status=failed + R2），且不重试；
4. 通道挂掉不影响主链路——⑧ 校验、报告生成照常。

对应实现见 app/expert_imaging/。
"""

import asyncio
from types import SimpleNamespace

import pytest

import app.expert_imaging as ei
from app.agent.nodes.doc import doc_node
from app.agent.state import initial_state
from app.expert_imaging import registry, run_experts
from app.expert_imaging.adapters import StubImagingExpert
from app.expert_imaging.contract import ExamRef, ExpertStatus, Finding, FindingReport

REFS = [{"ref": "trace-1/a.png", "modality": "CT", "body_part": "chest"}]


class BoomExpert:
    name = "boom"
    version = "0.1"
    modality = ["CT"]
    body_part: list[str] = []

    async def infer(self, exam_ref: ExamRef) -> FindingReport:
        raise RuntimeError(f"vendor 500 on {exam_ref.ref}")


class SlowExpert:
    name = "slow"
    version = "0.1"
    modality: list[str] = []
    body_part: list[str] = []

    async def infer(self, exam_ref: ExamRef) -> FindingReport:
        await asyncio.sleep(2)
        return FindingReport(exam_ref=exam_ref.ref, model_name="slow")


def patch_settings(monkeypatch, *, enabled: bool, timeout_s: int = 1) -> None:
    """只替换专家通道读到的配置，避免改动全局 settings。"""
    monkeypatch.setattr(
        ei,
        "get_settings",
        lambda: SimpleNamespace(expert_imaging_enabled=enabled, expert_imaging_timeout_s=timeout_s),
    )


# --------------------------------------------------------------------------
# run_experts 层
# --------------------------------------------------------------------------
async def test_disabled_channel_makes_no_call():
    result = await run_experts(REFS)

    assert result.reports == []
    assert result.adapters == 0
    assert result.notes == ["expert_channel_disabled"]


async def test_enabled_without_adapter_is_not_a_degradation(monkeypatch):
    patch_settings(monkeypatch, enabled=True)

    result = await run_experts(REFS)

    assert result.reports == []
    assert result.degraded == []  # 没配模型不是故障
    assert result.notes == ["no_adapter:CT"]


async def test_stub_adapter_returns_contract(monkeypatch):
    patch_settings(monkeypatch, enabled=True)
    registry.register(StubImagingExpert(), enabled=True)

    result = await run_experts(REFS)

    report = result.ok_reports[0]
    assert report.model_name == "stub_ct"
    assert report.model_version == "stub-0.0.1"
    assert report.status is ExpertStatus.OK
    finding = report.findings[0]
    assert finding.sign == "stub_nodule"
    assert finding.measure is not None and finding.measure.unit == "mm"
    assert finding.evidence_image == "trace-1/a.png"


async def test_registered_but_disabled_is_not_called(monkeypatch):
    patch_settings(monkeypatch, enabled=True)
    registry.register(StubImagingExpert(), enabled=False)

    result = await run_experts(REFS)

    assert result.reports == []
    assert result.notes == ["no_adapter:CT"]


async def test_adapter_exception_becomes_failed_report(monkeypatch):
    patch_settings(monkeypatch, enabled=True)
    registry.register(BoomExpert(), enabled=True)

    result = await run_experts(REFS)

    assert result.reports[0].status is ExpertStatus.FAILED
    assert result.reports[0].error == "RuntimeError"
    assert result.degraded[0]["code"] == "expert_failed"
    assert result.degraded[0]["layer"] == "R2"


async def test_adapter_timeout_is_not_retried(monkeypatch):
    patch_settings(monkeypatch, enabled=True, timeout_s=1)
    registry.register(SlowExpert(), enabled=True)

    result = await run_experts(REFS)

    assert len(result.reports) == 1  # 只调一次，不重试
    assert result.reports[0].status is ExpertStatus.FAILED
    assert result.reports[0].error == "timeout"
    assert result.reports[0].latency_ms >= 900


def test_registry_match_rules():
    registry.register(StubImagingExpert(), enabled=True)

    assert [a.name for a in registry.get_enabled("CT", "chest")] == ["stub_ct"]
    assert [a.name for a in registry.get_enabled("ct", "")] == ["stub_ct"]  # 大小写不敏感
    assert registry.get_enabled("MRI", "chest") == []  # 模态不符
    # 查询侧不知道模态时，只接受"不限模态"的模型：宁可漏调，不可错配
    assert registry.get_enabled("", "chest") == []


# --------------------------------------------------------------------------
# ③ 节点层
# --------------------------------------------------------------------------
async def test_doc_node_expert_only_when_no_images(monkeypatch):
    patch_settings(monkeypatch, enabled=True)
    registry.register(StubImagingExpert(), enabled=True)

    out = await doc_node(initial_state(trace_id="t-expert", exam_refs=REFS))

    assert len(out["expert_findings"]) == 1
    assert out["expert_findings"][0]["model_version"] == "stub-0.0.1"
    assert out["extract_confidence"]["overall"] == 0.8
    assert out["extract_hit_rate"] == 1.0
    assert out["missing"] == []  # 有专家结果就不该标"缺图"


async def test_doc_node_without_expert_keeps_old_behaviour(monkeypatch):
    patch_settings(monkeypatch, enabled=False)

    out = await doc_node(initial_state(trace_id="t-noimg", exam_refs=REFS))

    assert out["missing"] == ["image_missing"]
    assert out.get("expert_findings", []) == []


async def test_doc_node_failed_expert_still_returns_missing(monkeypatch):
    """模型失败 + 没有照片：按缺字段处理，而不是抛异常拖垮整单。"""
    patch_settings(monkeypatch, enabled=True)
    registry.register(BoomExpert(), enabled=True)

    out = await doc_node(initial_state(trace_id="t-fail", exam_refs=REFS))

    assert out["missing"] == ["image_missing"]
    assert out["degraded"][0]["code"] == "expert_failed"


async def test_expert_findings_carry_no_diagnosis_field():
    """契约层面的护栏：Finding 不允许出现诊断性字段。"""
    report = await StubImagingExpert().infer(ExamRef(ref="trace-1/a.png", modality="CT"))

    allowed = {
        "sign",
        "location_text",
        "location_type",
        "location_value",
        "measure",
        "confidence",
        "evidence_image",
    }
    assert set(report.findings[0].model_dump()) == allowed


def test_finding_confidence_cannot_exceed_one():
    """置信度由模型自报，越界必须被拦下——否则会污染下游三因子。"""
    with pytest.raises(ValueError):
        Finding(sign="x", confidence=1.4)
