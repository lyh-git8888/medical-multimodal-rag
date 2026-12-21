"""危急值判定 + 复核。

两层：
1. **阈值命中**（`is_critical`）：value 落进 `critical[std]` 的 low/high 区间 → 判危急；
2. **三层复核**（`verify`）：量级合理性 → 单位白名单 → 二次 OCR 交叉验证。

阈值与复核参数（plausible、ocr_tolerance）全部来自 `data/ir/critical.yaml`；
没有 YAML 也能跑（内置兜底），只是阈值会跟 demo 版一致，上线必须换。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from app.core.logging import get_logger

log = get_logger("app.ir.critical")

_YAML_PATH = Path("data/ir/critical.yaml")
_FALLBACK_TOLERANCE = 0.05
_FALLBACK_CRITICAL: dict[str, dict[str, Any]] = {
    "血红蛋白": {"unit": "g/L", "plausible": [20, 250], "low": 60, "high": 200},
    "白细胞计数": {"unit": "10^9/L", "plausible": [0.1, 200], "low": 2.0, "high": 30.0},
    "血小板计数": {"unit": "10^9/L", "plausible": [1, 2000], "low": 30.0, "high": 1000.0},
    "血钾": {"unit": "mmol/L", "plausible": [1.0, 12.0], "low": 2.5, "high": 6.5},
    "血钠": {"unit": "mmol/L", "plausible": [115, 180], "low": 120, "high": 160},
    "血糖": {"unit": "mmol/L", "plausible": [0.5, 80], "low": 2.8, "high": 22.0},
    "肌酐": {"unit": "umol/L", "plausible": [10, 3000], "low": None, "high": 700},
}


@lru_cache(maxsize=1)
def _load() -> dict[str, Any]:
    tolerance = _FALLBACK_TOLERANCE
    critical: dict[str, dict[str, Any]] = {}
    if _YAML_PATH.is_file():
        try:
            raw = yaml.safe_load(_YAML_PATH.read_text(encoding="utf-8")) or {}
            tolerance = float(raw.get("tolerance") or tolerance)
            for std, entry in (raw.get("critical") or {}).items():
                if not isinstance(entry, dict):
                    continue
                critical[str(std)] = dict(entry)
        except (yaml.YAMLError, OSError, ValueError) as exc:
            log.warning("critical.broken", extra={"exc_type": type(exc).__name__})
            critical = {}
    else:
        log.warning("critical.missing", extra={"hint": str(_YAML_PATH)})

    for std, entry in _FALLBACK_CRITICAL.items():
        critical.setdefault(std, entry)

    log.info("critical.loaded", extra={"path": str(_YAML_PATH), "items": len(critical), "tolerance": tolerance})
    return {"tolerance": tolerance, "critical": critical}


def reload() -> None:
    _load.cache_clear()
    log.info("critical.reloaded")


def is_critical(std: str | None, value: float) -> bool:
    """阈值命中。找不到 std 或阈值没配置 → False（不判危急）。"""
    if not std:
        return False
    entry = _load()["critical"].get(std)
    if not entry:
        return False
    low = entry.get("low")
    high = entry.get("high")
    if low is not None and value < float(low):
        return True
    if high is not None and value > float(high):
        return True
    return False


def verify(
    std: str,
    value: float,
    unit_known: bool,
    second_ocr: dict[str, float] | None = None,
) -> tuple[bool, str]:
    """三层复核。返回 (通过, 失败原因)。失败原因给 missing_reason 用。

    层1：量级合理性 —— 超 plausible 说明位数/单位错
    层2：单位白名单 —— 未知单位没法换算比对阈值
    层3：二次 OCR —— 与首次抽取偏差超 tolerance
    """
    data = _load()
    entry = data["critical"].get(std)
    if not entry:
        return False, "no_rule"

    plausible = entry.get("plausible")
    if plausible:
        p_low, p_high = float(plausible[0]), float(plausible[1])
        if not (p_low <= value <= p_high):
            return False, "magnitude_implausible"

    if not unit_known:
        return False, "unit_unknown"

    second = second_ocr or {}
    if std in second:
        try:
            ref_value = float(second[std])
        except (TypeError, ValueError):
            return False, "ocr_unparsable"
        base = abs(ref_value) or 1.0
        tolerance = float(data["tolerance"])
        if abs(value - ref_value) / base > tolerance:
            return False, "ocr_mismatch"

    return True, ""


__all__ = ["is_critical", "reload", "verify"]
