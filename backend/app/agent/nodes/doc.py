"""③ 图文理解节点：图片 → 结构化字段。

链路（文档 01 §2 的 ③）：
    多图并行抽取（map） → 逐页结构化 → 合并（reduce） → Schema 校验 → 缺失标注

实现在 `app/doc_understanding/`，本节点只做三件事：
1. 把图交给 `understand()`，拿到已经归一化、合并、校验过的结果；
2. 把结果映射进 State（raw_extract / extract_confidence / missing / degraded / ocr_fallback）；
3. 决定异常层级——全部页读不出才是 R3，其余都是 R2 或业务性缺失。

三条纪律：
1. **单页失败不拖垮整单**：一张图不可读属于 R2（其余页继续），全部不可读才是 R3；
2. **冲突不全信单条**：多图同字段取后页，但把差异写进 `conflict[]` 交给 ⑧ 复核；
3. **抽不到就标 missing**：不补、不猜，`extract_hit_rate` 供 ② 判断是否重分诊。
"""

from __future__ import annotations

from typing import Any

from app.agent.state import AgentState
from app.core.errors import ImageUnreadableError
from app.core.logging import get_logger
from app.doc_understanding import understand

log = get_logger("app.agent.nodes.doc")


async def doc_node(state: AgentState) -> dict[str, Any]:
    """返回增量：raw_extract / extract_confidence / ocr_fallback / extract_hit_rate / missing / degraded。"""
    image_refs = state.get("image_refs") or []
    doc_type = state.get("doc_type") or "unknown"

    if not image_refs:
        # 旁路 A 不会走到这里；真走到说明图配置错了，按缺字段处理而不是抛异常
        log.warning("doc.no_images", extra={"doc_type": doc_type})
        return {
            "raw_extract": {},
            "extract_confidence": {"overall": 0.0},
            "ocr_fallback": False,
            "extract_hit_rate": 0.0,
            "missing": ["image_missing"],
            "node_visits": ["doc"],
        }

    try:
        result = await understand(image_refs, doc_type)
    except ImageUnreadableError as exc:
        # 一页都读不出来：R3。这里不吞，交给 runtime 归一成 error 响应
        log.error("doc.all_pages_failed", extra={"doc_type": doc_type, "pages": len(image_refs)})
        raise exc

    # raw_extract 里保留 conflict：⑧ 复核需要看到"哪两个值打架"
    raw_extract: dict[str, Any] = dict(result.payload)
    if result.conflicts:
        raw_extract["conflict"] = result.conflicts

    updates: dict[str, Any] = {
        "raw_extract": raw_extract,
        "extract_confidence": {"overall": result.confidence},
        "ocr_fallback": result.ocr_used,
        "extract_hit_rate": result.hit_rate,
        "missing": result.missing,
        "node_visits": ["doc"],
    }
    if result.degraded:
        updates["degraded"] = result.degraded

    log.info(
        "doc.done",
        extra={
            "doc_type": doc_type,
            "pages": result.pages,
            "ok_pages": result.ok_pages,
            "confidence": result.confidence,
            "hit_rate": result.hit_rate,
            "conflicts": len(result.conflicts),
            "ocr_fallback": result.ocr_used,
            "missing": len(result.missing),
        },
    )
    return updates


__all__ = ["doc_node"]
