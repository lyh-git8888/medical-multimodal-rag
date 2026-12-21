"""多页合并（map-reduce 的 reduce）：一张单子拍成几页时，把它们拼回一份。

规则不是"后页覆盖"这么简单，分三类：

1. **列表型**（items / findings / impression / medications）：按语义键去重合并。
   `items` 用指标名做键——两页都拍了"血钾"且数值不同，那是**真冲突**，
   不能简单"后者为准"（可能是两天的单子被一起拍了），必须留痕交给 ⑧ 复核；
2. **标量型**（report_date / patient_name 等）：保留后页值，但差异写进 conflict；
3. **元信息**（`_` 开头）：不合并，避免 `_confidence` 被覆盖成最后一页的值。

合并结果里始终不含 `conflict`，冲突由调用方决定挂到 State 的哪个字段——
这里只保证「数据不会被静默丢弃」。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# 列表型字段：整段拼接没有意义，必须按语义键合并
_LIST_KEYS = ("items", "findings", "impression", "medications", "diagnosis")
# 这些列表的元素是字符串，按内容去重即可
_TEXT_LIST_KEYS = {"findings", "impression", "medications", "diagnosis"}


@dataclass
class MergeResult:
    merged: dict[str, Any]
    conflicts: list[dict[str, Any]] = field(default_factory=list)

    @property
    def has_conflict(self) -> bool:
        return bool(self.conflicts)

    def conflict_fields(self) -> list[str]:
        return sorted({str(item.get("field")) for item in self.conflicts})


def _merge_items(pages: list[tuple[int, list[Any]]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按指标名合并。同名但数值不同 → 后者保留 + 记冲突（value 差异比"拍到了两遍"更重要）。"""
    merged: list[dict[str, Any]] = []
    index: dict[str, dict[str, Any]] = {}
    conflicts: list[dict[str, Any]] = []

    for page_no, items in pages:
        for item in items or []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            if not name:
                continue

            current = index.get(name)
            if current is None:
                record = dict(item)
                record["_page"] = page_no
                index[name] = record
                merged.append(record)
                continue

            # 同指标再出现：补空字段；值不同则留痕
            for key, value in item.items():
                if key == "name" or value in (None, ""):
                    continue
                previous = current.get(key)
                if previous in (None, ""):
                    current[key] = value
                elif previous != value and key in ("value", "value_text", "unit", "ref_raw"):
                    conflicts.append(
                        {
                            "field": f"items.{name}.{key}",
                            "kept": f"page{page_no}",
                            "values": [previous, value],
                        }
                    )
                    current[key] = value
                    current["_page"] = page_no

    for record in merged:
        record.pop("_page", None)
    return merged, conflicts


def _merge_text_list(pages: list[tuple[int, list[Any]]]) -> list[str]:
    """文本列表按内容去重、保序拼接。重复的"建议随访"不该在报告里出现两次。"""
    seen: set[str] = set()
    result: list[str] = []
    for _, values in pages:
        for value in values or []:
            text = str(value).strip()
            if text and text not in seen:
                seen.add(text)
                result.append(text)
    return result


def merge_pages(pages: list[tuple[int, dict[str, Any]]]) -> MergeResult:
    """`pages` 为 `[(页码, 抽取结果), ...]`，页码从 1 开始。"""
    merged: dict[str, Any] = {}
    conflicts: list[dict[str, Any]] = []
    list_buckets: dict[str, list[tuple[int, list[Any]]]] = {key: [] for key in _LIST_KEYS}

    for page_no, doc in pages:
        for key, value in (doc or {}).items():
            if key.startswith("_"):
                continue

            if key in _LIST_KEYS:
                if isinstance(value, list) and value:
                    list_buckets[key].append((page_no, value))
                continue

            if key not in merged:
                merged[key] = value
                continue
            if merged[key] == value:
                continue
            conflicts.append({"field": key, "kept": f"page{page_no}", "values": [merged[key], value]})
            merged[key] = value

    for key, buckets in list_buckets.items():
        if not buckets:
            continue
        if key == "items":
            items, item_conflicts = _merge_items(buckets)
            conflicts.extend(item_conflicts)
            if items:
                merged[key] = items
        elif key in _TEXT_LIST_KEYS:
            texts = _merge_text_list(buckets)
            if texts:
                merged[key] = texts
        else:
            flat: list[Any] = []
            for _, values in buckets:
                flat.extend(values)
            if flat:
                merged[key] = flat

    return MergeResult(merged=merged, conflicts=conflicts)


__all__ = ["MergeResult", "merge_pages"]
