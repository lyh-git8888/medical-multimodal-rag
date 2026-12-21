"""患者隐私脱敏（① 网关在「进图之前」执行的最后一步）。

原则：
1. **只替换不删除**：命中处替换成 `[姓名]` `[手机号]` 这类占位符，保留文本可读性与句子结构，
   下游抽取仍能判断"这里有个地址"，但拿不到真实内容；
2. **安全优先**：身份证只按格式命中即脱敏，不做校验位豁免——宁可多脱一位，不漏一位；
3. **长数字优先**：先处理身份证再做手机号，避免 18 位号码被手机号规则从中间切走；
4. **可审计**：返回各类命中的次数，写审计日志（不含原文），用于发现异常上传。

姓名与地址没有通用边界，因此只处理「标签 + 值」形式（`姓名：张三`、`住址：xx路x号`），
不做无标签全文猜测，避免把"张医生建议复查"里的正常词误杀。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from app.core.config import Settings, get_settings

# 占位符：方括号 + 类别，前端可据此高亮「此处已脱敏」
PLACEHOLDER = {
    "name": "[姓名]",
    "phone": "[手机号]",
    "id_card": "[身份证]",
    "mrn": "[病历号]",
    "address": "[地址]",
}

# 18 位（末位可为 X）或 15 位；前后不能紧邻数字
_ID_CARD_RE = re.compile(r"(?<!\d)(?:\d{17}[\dXx]|\d{15})(?!\d)")
# 大陆手机号；同样加数字边界
_PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d{9})(?!\d)")
# 标签式病历号：标签保留，值替换
_MRN_RE = re.compile(
    r"((?:病历号|住院号|门诊号|就诊号|病案号)\s*[:：]?\s*)([A-Za-z0-9\-]{4,24})"
)
# 标签式姓名：值后面必须是空白、标点或行尾，避免把「张三男」整段吃掉
_NAME_RE = re.compile(
    r"((?:患者|病人|姓名)\s*[:：]?\s*)([\u4e00-\u9fa5]{2,4})(?=[\s，,。;；、]|$)"
)
# 标签式地址：值到行尾或标点为止。
# 值前禁止冒号/空白/`[`：否则 `[:：]?` 会退化成「不匹配冒号」，把 "：[地址]" 当成新地址二次脱敏
_ADDRESS_RE = re.compile(
    r"((?:现住址|家庭住址|住址|地址)\s*[:：]?\s*)(?![\s\[：:])([^\n，,。;；]{4,60})"
)

# 各类开关与配置字段的对应关系
_SWITCH_FIELD = {
    "name": "privacy_mask_name",
    "phone": "privacy_mask_phone",
    "id_card": "privacy_mask_id_card",
    "mrn": "privacy_mask_mrn",
    "address": "privacy_mask_address",
}


@dataclass
class MaskResult:
    """脱敏结果。`hits` 只记次数，不记内容——审计要能证明脱过，但不能证明是什么。"""

    text: str
    hits: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.hits.values())

    @property
    def changed(self) -> bool:
        return self.total > 0


class PrivacyMasker:
    """按开关逐类脱敏。实例化时读取一次配置，运行期不变。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def _enabled(self, kind: str) -> bool:
        return bool(getattr(self._settings, _SWITCH_FIELD[kind], True))

    def mask(self, text: str) -> MaskResult:
        if not text:
            return MaskResult(text=text or "")

        hits: dict[str, int] = {}
        result = text

        # 顺序固定：长数字结构先处理，标签类后处理
        for kind, pattern in (
            ("id_card", _ID_CARD_RE),
            ("phone", _PHONE_RE),
        ):
            if not self._enabled(kind):
                continue
            result, count = pattern.subn(PLACEHOLDER[kind], result)
            if count:
                hits[kind] = hits.get(kind, 0) + count

        # 带捕获组的规则：只替换第二组，保留标签与前缀
        for kind, pattern in (
            ("mrn", _MRN_RE),
            ("name", _NAME_RE),
            ("address", _ADDRESS_RE),
        ):
            if not self._enabled(kind):
                continue
            result, count = pattern.subn(lambda m, k=kind: m.group(1) + PLACEHOLDER[k], result)
            if count:
                hits[kind] = hits.get(kind, 0) + count

        return MaskResult(text=result, hits=hits)

    def mask_obj(self, obj: Any, depth: int = 0) -> Any:
        """递归脱敏 dict / list / str。用于 raw_extract 这类嵌套结构。"""
        if depth > 6:
            return obj
        if isinstance(obj, str):
            return self.mask(obj).text
        if isinstance(obj, dict):
            return {k: self.mask_obj(v, depth + 1) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.mask_obj(item, depth + 1) for item in obj]
        return obj


@lru_cache(maxsize=1)
def get_masker() -> PrivacyMasker:
    return PrivacyMasker()


def mask_text(text: str) -> MaskResult:
    """便捷入口。需要自定义开关时直接 `PrivacyMasker(settings)`。"""
    return get_masker().mask(text)


__all__ = ["MaskResult", "PrivacyMasker", "get_masker", "mask_text", "PLACEHOLDER"]
