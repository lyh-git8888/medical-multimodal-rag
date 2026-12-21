"""参考区间与单位换算。

职责：
1. **解析单据 ref_raw**："130-175" / "<5.0" / "1.2×10^9" 等形式 → RefRange(low, high, source=doc)；
2. **单位换算**：g/dL→g/L、mmol/L→mmol/L（大小写归一），value 与 ref_range 一起乘以系数；
3. **词典兜底**：单据没给 ref_raw 但 std 在词典里有默认区间，回落到 source=dict（报告需脚注）。

不做的事：归一化（term_dict 管）、危急值判定（critical 管）。
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from app.core.logging import get_logger
from app.core.schemas import Flag, RefRange, RefRangeSource

log = get_logger("app.ir.ref_range")

# YAML 路径 + 内置兜底
_YAML_PATH = Path("data/ir/ref_range.yaml")

_FALLBACK_UNITS: dict[str, tuple[str, float]] = {
    "g/l": ("g/L", 1.0), "g/dl": ("g/L", 10.0),
    "mg/l": ("mg/L", 1.0), "mg/dl": ("mg/L", 10.0),
    "mmol/l": ("mmol/L", 1.0), "umol/l": ("umol/L", 1.0), "μmol/l": ("umol/L", 1.0),
    "fl": ("fL", 1.0), "pg": ("pg", 1.0), "%": ("%", 1.0),
    "10^9/l": ("10^9/L", 1.0), "10*9/l": ("10^9/L", 1.0), "×10^9/l": ("10^9/L", 1.0),
}

_FALLBACK_RANGES: dict[str, dict[str, Any]] = {
    "血红蛋白": {"unit": "g/L", "low": 130, "high": 175},
    "白细胞计数": {"unit": "10^9/L", "low": 4.0, "high": 10.0},
    "血小板计数": {"unit": "10^9/L", "low": 125, "high": 350},
    "血钾": {"unit": "mmol/L", "low": 3.5, "high": 5.5},
    "肌酐": {"unit": "umol/L", "low": 44, "high": 133},
    "血糖": {"unit": "mmol/L", "low": 3.9, "high": 6.1},
}

# 解析用：把各种破折号 / 全角符号先统一，再按 - / 至 / ~ 切
_DASH = ["–", "—", "~", "～", "至", "—"]


@lru_cache(maxsize=1)
def _load() -> dict[str, Any]:
    """读 YAML；失败回落内置兜底。"""
    if not _YAML_PATH.is_file():
        log.warning("ref_range.missing", extra={"hint": str(_YAML_PATH)})
        return {"units": dict(_FALLBACK_UNITS), "ranges": dict(_FALLBACK_RANGES)}
    try:
        raw = yaml.safe_load(_YAML_PATH.read_text(encoding="utf-8")) or {}
    except (yaml.YAMLError, OSError) as exc:
        log.warning("ref_range.broken", extra={"exc_type": type(exc).__name__})
        return {"units": dict(_FALLBACK_UNITS), "ranges": dict(_FALLBACK_RANGES)}

    units: dict[str, tuple[str, float]] = {}
    for key, value in (raw.get("units") or {}).items():
        if isinstance(value, list) and len(value) == 2:
            units[str(key).strip().lower().replace(" ", "")] = (str(value[0]), float(value[1]))
    for key, value in _FALLBACK_UNITS.items():
        units.setdefault(key, value)

    ranges: dict[str, dict[str, Any]] = {}
    for std, entry in (raw.get("ranges") or {}).items():
        if not isinstance(entry, dict):
            continue
        ranges[str(std)] = {
            "unit": str(entry.get("unit") or ""),
            "low": entry.get("low"),
            "high": entry.get("high"),
        }
    for std, entry in _FALLBACK_RANGES.items():
        ranges.setdefault(std, entry)

    log.info("ref_range.loaded", extra={"path": str(_YAML_PATH), "units": len(units), "ranges": len(ranges)})
    return {"units": units, "ranges": ranges}


def reload() -> None:
    _load.cache_clear()
    log.info("ref_range.reloaded")


def unit_lookup(unit_raw: str | None) -> tuple[str | None, float, bool]:
    """查单位。返回 (标准单位, 换算系数, 是否白名单命中)。

    第三个 bool 给**危急值复核**用：未知单位要拦成 unit_unknown。
    常规 IR 阶段仍然返回原样（避免误把稀有的合法单位判成错）。
    """
    if not unit_raw:
        return None, 1.0, True
    key = str(unit_raw).strip().lower().replace(" ", "")
    units = _load()["units"]
    hit = units.get(key)
    if hit is None:
        return str(unit_raw).strip(), 1.0, False
    std, factor = hit
    return std, factor, True


def parse_doc_ref(raw: str | None) -> RefRange:
    """解析单据上写的参考区间文本。解析失败不猜，返回空 RefRange。"""
    if not raw:
        return RefRange()
    text = str(raw)
    # 统一破折号 & 全角减号
    for dash in _DASH + ["－"]:
        text = text.replace(dash, "-")
    text = text.strip()

    # 先试试带比较符的单侧："<5.0" / ">200" / "≤3.5"
    match = re.match(r"^[<>≤≥＜＞]+\s*([+-]?\d+(?:\.\d+)?)$", text)
    if match:
        value = float(match.group(1))
        if text[0] in ("<", "＜"):
            return RefRange(high=value, raw=str(raw), source=RefRangeSource.DOC)
        return RefRange(low=value, raw=str(raw), source=RefRangeSource.DOC)

    # 双侧 "low-high"
    if "-" in text:
        left, _, right = text.partition("-")
        # 防 "-" 本身是数值前缀的场景：先看左右能不能都转 float
        try:
            low = float(left.strip())
            high = float(right.strip())
        except ValueError:
            return RefRange(raw=str(raw), source=RefRangeSource.NONE)
        if low > high:
            # 非法上下界：不猜、不用词典兜底（单据写错了）
            return RefRange(raw=str(raw), source=RefRangeSource.NONE)
        return RefRange(low=low, high=high, raw=str(raw), source=RefRangeSource.DOC)

    # 单个数字：不解释（单据不可能只有一个参考值）
    return RefRange(raw=str(raw), source=RefRangeSource.NONE)


def fallback_range(std: str | None) -> tuple[RefRange, float, bool]:
    """词典兜底区间。返回 (RefRange(source=dict), 词典单位系数, 是否命中词典)。

    为什么返回系数：当单据没写 ref_raw 但有 value，词典区间的单位可能与
    单据 value 用的单位不同（词典写 g/L，单据写 g/dL），需要换算后再比。
    调用方负责再查一次单据的单位换系数，两者相乘。
    """
    if not std:
        return RefRange(), 1.0, False
    entry = _load()["ranges"].get(std)
    if entry is None:
        return RefRange(), 1.0, False
    # 词典单位的换算系数（用来把词典区间 × 单据单位系数后对齐）
    dict_unit = str(entry.get("unit") or "")
    _, dict_factor, _ = unit_lookup(dict_unit)
    low = entry.get("low")
    high = entry.get("high")
    ref = RefRange(
        low=None if low is None else float(low),
        high=None if high is None else float(high),
        raw=f"[dict]{dict_unit}",
        source=RefRangeSource.DICT,
    )
    return ref, dict_factor, True


def apply_factor(ref: RefRange, factor: float) -> RefRange:
    """给 RefRange 整体乘系数。用于 g/dL→g/L 这类换算：value 和 ref 一起乘才对。"""
    if ref.source is RefRangeSource.NONE or factor == 1.0:
        return ref
    return RefRange(
        low=None if ref.low is None else round(ref.low * factor, 4),
        high=None if ref.high is None else round(ref.high * factor, 4),
        raw=ref.raw,
        source=ref.source,
    )


def flag_of(value: float, ref: RefRange) -> Flag:
    """数值 vs 区间 → Flag。没有区间 → UNKNOWN。"""
    if ref.source is RefRangeSource.NONE or (ref.low is None and ref.high is None):
        return Flag.UNKNOWN
    if ref.low is not None and value < ref.low:
        return Flag.LOW
    if ref.high is not None and value > ref.high:
        return Flag.HIGH
    return Flag.NORMAL


__all__ = [
    "apply_factor",
    "fallback_range",
    "flag_of",
    "parse_doc_ref",
    "reload",
    "unit_lookup",
]
