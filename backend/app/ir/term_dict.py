"""术语归一词典。

职责单一：给"单据上写的名字"映射"系统统一口径的标准名"。
不做单位换算、不做数值判断——那些在别的模块。

词典放 `data/ir/term_dict.yaml`。**启动时读一次，运行期缓存**；
热更新靠 `reload()` 手动触发（改完 YAML 不用重启服务）。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

from app.core.logging import get_logger

log = get_logger("app.ir.term_dict")

# 内置兜底：YAML 读不到（路径错 / 新环境还没建 data/ir）时保证返回一致结果
_FALLBACK: dict[str, str] = {
    "hgb": "血红蛋白", "hb": "血红蛋白", "hemoglobin": "血红蛋白",
    "mcv": "平均红细胞体积", "mch": "平均红细胞血红蛋白量", "mchc": "平均红细胞血红蛋白浓度",
    "wbc": "白细胞计数", "plt": "血小板计数", "rbc": "红细胞计数",
    "cr": "肌酐", "scr": "肌酐", "creatinine": "肌酐",
    "alt": "丙氨酸氨基转移酶", "gpt": "丙氨酸氨基转移酶",
    "ast": "天门冬氨酸氨基转移酶", "got": "天门冬氨酸氨基转移酶",
    "glu": "血糖", "fbg": "空腹血糖",
    "k": "血钾", "钾": "血钾", "k+": "血钾",
    "na": "血钠", "钠": "血钠",
    "tsh": "促甲状腺激素",
    "hba1c": "糖化血红蛋白",
}

_DICT_PATH = Path("data/ir/term_dict.yaml")


@lru_cache(maxsize=1)
def _load() -> dict[str, str]:
    """读 YAML，键统一小写。失败回落内置兜底，只告警不报错。"""
    path = _DICT_PATH
    if not path.is_file():
        log.warning("term_dict.missing", extra={"hint": str(path)})
        return dict(_FALLBACK)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (yaml.YAMLError, OSError) as exc:
        log.warning("term_dict.broken", extra={"exc_type": type(exc).__name__})
        return dict(_FALLBACK)
    normalized: dict[str, str] = {}
    for key, value in raw.items():
        normalized[str(key).strip().lower()] = str(value).strip()
    # 内置兜底补 YAML 没有的 key
    for key, value in _FALLBACK.items():
        normalized.setdefault(key, value)
    log.info("term_dict.loaded", extra={"path": str(path), "keys": len(normalized)})
    return normalized


def normalize(name: str | None) -> str | None:
    """把单据上的名字换成标准名。找不到就返回原名字（不猜）。"""
    if not name:
        return None
    key = str(name).strip().lower()
    if not key:
        return None
    return _load().get(key, str(name).strip())


def reload() -> None:
    """热更新：改了 YAML 不用重启服务。"""
    _load.cache_clear()
    log.info("term_dict.reloaded")


def has_std(std: str) -> bool:
    """判断某个名字是不是词典里的标准名（给 critical / ref_range 用）。"""
    d = _load()
    # key → value；反查有没有 value == std
    return std in d.values()


__all__ = ["has_std", "normalize", "reload"]
