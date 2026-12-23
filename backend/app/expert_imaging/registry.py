"""模型注册表：登记、开关、按模态检索。

默认全部 `enabled=False`：影像是可选能力，接了模型也不会自动进主链路，
必须显式打开。医疗场景里"装上就自动生效"是最危险的默认值。

注册表本身不做 IO、不校验模型质量——它只回答一个问题：
「这次检查的模态 / 部位，有哪些已启用的模型该被调用」。
"""

from __future__ import annotations

import threading

from app.core.logging import get_logger
from app.expert_imaging.protocol import ImagingExpert

log = get_logger("app.expert_imaging.registry")

# name → (adapter, enabled)
_ENTRIES: dict[str, tuple[ImagingExpert, bool]] = {}
_LOCK = threading.Lock()


def register(adapter: ImagingExpert, *, enabled: bool = False) -> None:
    """登记一个模型。同名重复登记视为版本替换，开关状态以本次为准。"""
    with _LOCK:
        _ENTRIES[adapter.name] = (adapter, enabled)
    log.info(
        "expert.registered",
        extra={"name": adapter.name, "version": adapter.version, "enabled": enabled},
    )


def set_enabled(name: str, enabled: bool) -> bool:
    """打开 / 关闭某个模型。模型不存在返回 False（不抛异常，便于运营端批量操作）。"""
    with _LOCK:
        entry = _ENTRIES.get(name)
        if entry is None:
            return False
        _ENTRIES[name] = (entry[0], enabled)
    log.info("expert.toggled", extra={"name": name, "enabled": enabled})
    return True


def get_enabled(modality: str = "", body_part: str = "") -> list[ImagingExpert]:
    """取「已启用 且 模态/部位匹配」的模型。

    匹配规则：模型的 `modality` / `body_part` 为空表示不限；
    查询侧为空表示"不知道模态"，此时只返回不限模态的模型——
    宁可漏调，也不要把胸片模型套到头颅片上。
    """
    want_mod = (modality or "").strip().lower()
    want_part = (body_part or "").strip().lower()

    matched: list[ImagingExpert] = []
    with _LOCK:
        for adapter, enabled in _ENTRIES.values():
            if not enabled:
                continue
            if not _match(adapter.modality, want_mod):
                continue
            if not _match(adapter.body_part, want_part):
                continue
            matched.append(adapter)
    return matched


def _match(supported: list[str], wanted: str) -> bool:
    """空支持列表 = 不限；查询侧为空时只接受不限的模型。"""
    if not supported:
        return True
    if not wanted:
        return False
    return wanted in {item.strip().lower() for item in supported}


def list_all() -> list[dict[str, object]]:
    """运营 / 排查用：列出已登记模型及其开关状态。"""
    with _LOCK:
        return [
            {
                "name": adapter.name,
                "version": adapter.version,
                "modality": list(adapter.modality),
                "body_part": list(adapter.body_part),
                "enabled": enabled,
            }
            for adapter, enabled in _ENTRIES.values()
        ]


def clear() -> None:
    """清空注册表。只给测试用——生产环境重启即清空，不需要热卸载。"""
    with _LOCK:
        _ENTRIES.clear()


__all__ = ["clear", "get_enabled", "list_all", "register", "set_enabled"]
