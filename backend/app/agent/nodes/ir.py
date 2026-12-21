"""④ IR 归一节点：把「单据上写了什么」变成「系统统一口径」。

四件事（对应 `app/ir/` 里的三个模块）：
1. **术语归一**（term_dict）：HGB / Hb → 血红蛋白，避免检索时同一指标三种写法；
2. **单位换算 + 参考区间**（ref_range）：g/dL→g/L；单据优先 (source=doc)，词典兜底 (source=dict)；
3. **异常打标**：偏高 / 偏低 / **危急值**；
4. **危急值必须复核**（critical）：量级合理性 → 单位白名单 → 二次 OCR 交叉验证。

危急值在 ④ 复核而不是交给 ⑥ 推理：
误报危急值的代价高于漏报。复核不过不静默降级，置 `need_human=True`，强制走人工。

**所有规则/阈值都在 `data/ir/*.yaml`**，不在代码里硬编码——改检验科标准不该动代码。
"""

from __future__ import annotations

from typing import Any

from app.agent.state import AgentState
from app.core.logging import get_logger
from app.core.schemas import (
    Diagnosis,
    Flag,
    IRBundle,
    LabItem,
    Medication,
    RefRangeSource,
)
from app.ir import critical, ref_range, term_dict

log = get_logger("app.agent.nodes.ir")


# --------------------------------------------------------------------------
# 条目构造
# --------------------------------------------------------------------------
def _build_item(raw: dict[str, Any], second_ocr: dict[str, float]) -> LabItem:
    """把 VLM/Extractor 抽出来的一条指标 → LabItem（归一 + 打标 + 危急复核）。

    换算顺序必须正确：
    1. 查单据 ref_raw → 单据区间；
    2. 词典兜底区间（dict source，词典单位）；
    3. value × 单据单位系数；dict 区间 × （词典单位系数 / 单据单位系数）对齐后再比。

    为什么这么麻烦：词典统一按标准单位存（g/L、mmol/L），
    但单据写 g/dL 时 value 小 10 倍、词典区间是大单位——两边必须对齐后才能比。
    """
    name = str(raw.get("name") or raw.get("std") or "").strip()
    std = term_dict.normalize(name)

    # 单位：查白名单；返回 (标准单位, 单据单位系数, 是否白名单)
    unit_raw = raw.get("unit")
    unit_std, doc_factor, unit_known = ref_range.unit_lookup(unit_raw)

    # 数值
    value_raw = raw.get("value")
    value: float | None = None
    if value_raw is not None:
        try:
            value = float(value_raw) * doc_factor  # 对齐到标准单位
        except (TypeError, ValueError):
            value = None

    # 参考区间：单据 ref_raw 优先
    raw_ref = str(raw.get("ref_raw") or raw.get("ref_range") or "")
    ref = ref_range.parse_doc_ref(raw_ref)
    if ref.source is RefRangeSource.DOC and doc_factor != 1.0:
        # 单据区间也按单据单位写，需要一起乘系数
        ref = ref_range.apply_factor(ref, doc_factor)

    # 词典兜底：只有单据没给 ref_raw（source=NONE 且 low/high 都空）才回
    if ref.source is RefRangeSource.NONE:
        fallback, dict_factor, hit = ref_range.fallback_range(std)
        if hit:
            # value 已经乘过 doc_factor 对齐到「标准单位」，
            # 词典区间是词典单位（也是标准单位），但万一词典单位也不是标准单位，
            # 乘 dict_factor 对齐；若词典已是标准单位 dict_factor=1，无事
            ref = ref_range.apply_factor(fallback, dict_factor / doc_factor if doc_factor else dict_factor)

    # 打标
    flag = Flag.UNKNOWN
    if value is not None:
        flag = ref_range.flag_of(value, ref)

    # 危急值判定 + 复核
    critical_verified: bool | None = None
    missing_reason: str | None = None
    if value is None:
        missing_reason = "value_unparsed"
    elif critical.is_critical(std or "", value):
        flag = Flag.CRITICAL
        ok, reason = critical.verify(std or "", value, unit_known, second_ocr)
        critical_verified = ok
        if not ok:
            missing_reason = f"critical_{reason}"

    return LabItem(
        name=name or "unknown",
        std=std,
        value=value,
        value_text=raw.get("value_text"),
        unit=unit_std,
        ref_range=ref,
        flag=flag,
        critical_verified=critical_verified,
        missing_reason=missing_reason,
    )


def _build_diagnoses(raw: Any) -> list[Diagnosis]:
    out: list[Diagnosis] = []
    for entry in raw or []:
        if isinstance(entry, str) and entry.strip():
            out.append(Diagnosis(name=entry.strip()))
        elif isinstance(entry, dict) and entry.get("name"):
            out.append(Diagnosis(name=str(entry["name"]), icd=entry.get("icd")))
    return out


def _build_medications(raw: Any) -> list[Medication]:
    out: list[Medication] = []
    for entry in raw or []:
        if isinstance(entry, str) and entry.strip():
            out.append(Medication(name=entry.strip()))
        elif isinstance(entry, dict) and entry.get("name"):
            out.append(
                Medication(
                    name=str(entry["name"]),
                    generic=entry.get("generic"),
                    dose=entry.get("dose"),
                    freq=entry.get("freq"),
                    route=entry.get("route"),
                )
            )
    return out


# --------------------------------------------------------------------------
# 节点
# --------------------------------------------------------------------------
async def ir_node(state: AgentState) -> dict[str, Any]:
    """返回增量：ir / fields / dx / meds / missing / critical_verified（必要时 need_human）。"""
    raw = state.get("raw_extract") or {}
    second_ocr: dict[str, float] = raw.get("_ocr_second") or {}

    items = [
        _build_item(entry, second_ocr)
        for entry in (raw.get("items") or [])
        if isinstance(entry, dict)
    ]
    dx = _build_diagnoses(raw.get("diagnosis"))
    meds = _build_medications(raw.get("medications"))

    missing: list[str] = []
    for item in items:
        if item.missing_reason:
            missing.append(f"{item.missing_reason}:{item.std or item.name}")
        if item.flag is Flag.UNKNOWN and item.value is not None:
            missing.append(f"ref_range:{item.std or item.name}")
        if item.flag is Flag.CRITICAL and item.critical_verified is False:
            missing.append(f"critical_review:{item.std or item.name}")

    critical_hit = any(item.flag is Flag.CRITICAL for item in items)
    critical_verified = bool(
        critical_hit and all(item.critical_verified for item in items if item.flag is Flag.CRITICAL)
    )

    bundle = IRBundle(
        items=items,
        dx=dx,
        meds=meds,
        missing=missing,
        critical_verified=critical_verified,
    )

    updates: dict[str, Any] = {
        "ir": bundle.model_dump(),
        "fields": [item.model_dump() for item in items],
        "dx": [d.model_dump() for d in dx],
        "meds": [m.model_dump() for m in meds],
        "missing": missing,
        "critical_verified": critical_verified,
        "node_visits": ["ir"],
    }

    if critical_hit and not critical_verified:
        updates["need_human"] = True
        updates["human_reason"] = "critical_suspect"

    log.info(
        "ir.done",
        extra={
            "items": len(items),
            "low": sum(1 for i in items if i.flag is Flag.LOW),
            "high": sum(1 for i in items if i.flag is Flag.HIGH),
            "critical": sum(1 for i in items if i.flag is Flag.CRITICAL),
            "critical_verified": critical_verified,
            "missing": len(missing),
        },
    )
    return updates


__all__ = ["ir_node"]
