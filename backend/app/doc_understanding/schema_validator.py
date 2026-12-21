"""Schema 校验与归一化：把 VLM 抄下来的"字符串"变成能比较的字段。

三件事，按重要性排：

1. **归一化**（不做就会算错）：单据写 `"6.8"`、`"＜0.5"`、`"1.2×10^9"`、`"g/l"`，
   不转成数值与标准单位，后面的参考区间比较、危急值判定全部失效；
2. **必填校验**：模板里 `required_fields` 缺失就进 `missing`，由 ② 决定是否重分诊；
3. **别名收敛**：`K` / `K+` / `钾` 统一成 `血钾`，否则同一指标在 items 里出现三条，
   合并、去重、危急值判定都会各算一遍。

模板缺失时**不报错**，落到内置通用规则——新增单据类型不该因为没写模板就跑不通。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from app.core.logging import get_logger

log = get_logger("app.doc_understanding.schema_validator")

TEMPLATE_DIR = Path(__file__).parent / "templates"

# 通用兜底规则：没有模板的单据类型至少保证 items 结构被归一化
_GENERIC_TEMPLATE: dict[str, Any] = {
    "required_fields": [],
    "optional_fields": [],
    "item_required": ["name"],
    "item_types": {"name": "str", "value": "number", "value_text": "str", "unit": "str", "ref_raw": "str"},
    "aliases": {},
    "units": [],
}

# 全角 → 半角（数字、符号、小数点）。中文标点不动，正文里要保留
_FULLWIDTH = str.maketrans("０１２３４５６７８９．，＜＞＝－＋　", "0123456789.,<>=+- ")

# 形如 "<0.5"、"≥ 3.0" 的比较符：无法当数值参与区间比较，只能留作定性
_COMPARATOR = re.compile(r"^\s*(<=|>=|<|>|≤|≥|＜|＞|=)\s*")


@dataclass
class ValidationResult:
    ok: bool
    normalized: dict[str, Any]
    missing: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    hit_rate: float = 1.0


@lru_cache(maxsize=16)
def load_template(doc_type: str) -> dict[str, Any]:
    """读模板；没有或解析失败都用通用规则。结果缓存，避免每页读一次磁盘。"""
    path = TEMPLATE_DIR / f"{doc_type}.yaml"
    if not path.is_file():
        return dict(_GENERIC_TEMPLATE)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (yaml.YAMLError, OSError) as exc:
        log.warning("template.broken", extra={"doc_type": doc_type, "exc_type": type(exc).__name__})
        return dict(_GENERIC_TEMPLATE)

    template = {**_GENERIC_TEMPLATE, **raw}
    # 别名统一成 str->str，避免 YAML 把 `K+` 解析成奇怪类型
    template["aliases"] = {str(k): str(v) for k, v in (raw.get("aliases") or {}).items()}
    template["units"] = [str(unit) for unit in (raw.get("units") or [])]
    return template


def to_float(raw: Any) -> tuple[float | None, str]:
    """尽力转数值。返回 `(数值, 说明)`；说明非空表示"看起来是数值但带比较符/单位"。

    `"<0.5"` 这类**不转**：把 0.5 当结果会得出"低于参考下限"的错误结论，
    正确语义是"未检出"，应保留原文走 value_text。
    """
    if raw is None or isinstance(raw, bool):
        return None, ""
    if isinstance(raw, (int, float)):
        return float(raw), ""

    text = str(raw).translate(_FULLWIDTH).strip()
    if not text:
        return None, ""

    match = _COMPARATOR.match(text)
    if match:
        return None, text  # 带比较符 → 保留原文

    text = text.replace(",", "")
    # 抠出第一个数字（含科学计数法、负号），后面粘的单位丢掉
    num = re.match(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text)
    if not num:
        return None, text
    try:
        return float(num.group(0)), text[num.end():].strip()
    except ValueError:
        return None, text


def _normalize_unit(unit: Any, allowed: list[str]) -> tuple[str, str | None]:
    if unit is None:
        return "", None
    text = str(unit).translate(_FULLWIDTH).strip().replace(" ", "")
    if not text:
        return "", None
    # 大小写不敏感匹配白名单，命中即用白名单写法（"g/l" → "g/L"）
    lowered = {candidate.lower(): candidate for candidate in allowed}
    canonical = lowered.get(text.lower())
    if canonical:
        return canonical, None
    return text, f"单位 {text} 不在白名单"


def _normalize_item(item: Any, template: dict[str, Any]) -> dict[str, Any] | None:
    """单条指标归一化。`name` 都没有的条目直接丢——它无法被引用，留着只会污染计数。"""
    if not isinstance(item, dict):
        return None

    name_raw = str(item.get("name") or item.get("item") or "").strip()
    if not name_raw:
        return None
    aliases: dict[str, str] = template["aliases"]
    name = aliases.get(name_raw, aliases.get(name_raw.upper(), name_raw))

    value, leftover = to_float(item.get("value"))
    value_text = str(item.get("value_text") or "").strip()
    if value is None and leftover and not value_text:
        value_text = leftover  # `<0.5`、`阴性` 之类

    unit, unit_warning = _normalize_unit(item.get("unit"), template["units"])

    normalized: dict[str, Any] = {"name": name}
    if value is not None:
        normalized["value"] = round(value, 4)
    if value_text:
        normalized["value_text"] = value_text
    if unit:
        normalized["unit"] = unit
    ref_raw = str(item.get("ref_raw") or item.get("ref") or item.get("range") or "").strip()
    if ref_raw:
        normalized["ref_raw"] = ref_raw.translate(_FULLWIDTH)
    if unit_warning:
        normalized["_unit_warning"] = unit_warning
    return normalized


def validate(payload: dict[str, Any], doc_type: str = "unknown") -> ValidationResult:
    """归一化 + 必填校验。不抛异常：校验失败是**业务结论**，不是程序错误。"""
    template = load_template(doc_type)
    normalized: dict[str, Any] = {}
    errors: list[str] = []
    warnings: list[str] = []

    for key, value in (payload or {}).items():
        if key.startswith("_"):
            continue  # `_confidence` / `_stub` 是元信息，不进业务字段
        normalized[key] = value

    # items 归一化：保留顺序，同 name 的相邻重复项合并（保留首个非空值）
    items = normalized.get("items")
    if isinstance(items, list):
        cleaned: list[dict[str, Any]] = []
        index: dict[str, dict[str, Any]] = {}
        for raw_item in items:
            item = _normalize_item(raw_item, template)
            if item is None:
                continue
            existing = index.get(item["name"])
            if existing is None:
                index[item["name"]] = item
                cleaned.append(item)
                continue
            for key, value in item.items():
                existing.setdefault(key, value)
            warnings.append(f"指标 {item['name']} 重复出现，已合并")
        normalized["items"] = cleaned

        for position, item in enumerate(cleaned):
            for key in template["item_required"]:
                if not item.get(key):
                    errors.append(f"items[{position}] 缺少 {key}")
            if item.get("value") is None and not item.get("value_text"):
                errors.append(f"items[{position}]（{item.get('name')}）既无数值也无定性结果")
            if item.pop("_unit_warning", None):
                warnings.append(f"指标 {item['name']} 单位未识别")

    # 必填字段
    missing: list[str] = []
    required = [str(name) for name in template.get("required_fields") or []]
    for name in required:
        if not normalized.get(name):
            missing.append(f"extract:{name}")

    hit_rate = round((len(required) - len(missing)) / len(required), 3) if required else 1.0

    ok = not errors and not missing
    return ValidationResult(
        ok=ok,
        normalized=normalized,
        missing=missing,
        errors=errors,
        warnings=warnings,
        hit_rate=hit_rate,
    )


def reset_cache() -> None:
    """测试用：改了模板文件后清缓存。"""
    load_template.cache_clear()


__all__ = ["ValidationResult", "load_template", "reset_cache", "to_float", "validate"]
