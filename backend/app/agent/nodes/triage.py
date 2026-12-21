"""② 路由分诊节点。

职责：确定「看什么、走哪条路」——意图、单据类型、下游链路。
不做抽取、不碰检索，只写三个键：`intent / doc_type / task_type`。

实现策略（M1 阶段）：
先走**确定性规则**（关键词 + 是否有图），不调用 LLM。
理由：分诊错一次的代价是整条链路跑偏，规则的可解释性在这里比模型泛化更重要；
后续接入 `app/routing/` 下的分类器时，只替换 `classify_intent` / `classify_doc_type` 两个函数，
节点与图结构不动。

重分诊：图上表现为 ② 自环，实际入口在 ③ 之后（命中率是 ③ 的产出）。
本节点通过 `node_visits` 里是否已出现过自己来判断「这是第一次还是重分诊」，
重分诊时扣一次 `triage_retry`（上限 1）。
"""

from __future__ import annotations

from typing import Any

from app.agent.budget import BudgetKind, spend
from app.agent.state import AgentState
from app.core.errors import SchemaValidationError
from app.core.logging import get_logger

log = get_logger("app.agent.nodes.triage")

# 意图关键词：按「越具体越优先」排序，先命中先返回
_INTENT_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("medication_consult", ("能一起吃", "一起吃", "相互作用", "副作用", "不良反应", "停药",
                            "饭前", "饭后", "剂量", "吃多少", "哺乳", "孕妇能吃")),
    ("knowledge_qa", ("什么是", "为什么", "怎么理解", "有什么区别", "正常值是多少",
                      "参考范围是多少", "会不会遗传")),
]

# 单据类型关键词：命中即定类型；多种单据同时出现时按下列顺序取第一个
_DOC_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("prescription", ("处方", "Rp", "RP", "用法用量", "开具")),
    ("discharge", ("出院小结", "出院记录", "入院日期", "出院诊断")),
    ("lab_report", ("检验", "生化", "血常规", "尿常规", "参考值", "参考范围", "参考区间",
                    "项目名称", "g/L", "mmol", "10^9", "血红蛋白", "白细胞", "血小板",
                    "肌酐", "转氨酶", "血糖", "血脂",
                    # 英文缩写：用户常直接报指标名而不说"检验单"
                    "hgb", "wbc", "rbc", "plt", "mcv", "mchc", "crp", "hba1c",
                    "alt", "ast", "tsh", "inr", "trop", "mmol/l", "g/l")),
    ("imaging_report", ("影像", "CT", "MRI", "磁共振", "超声", "B超", "DR", "X线", "平片", "放射科")),
    ("medical_record", ("病历", "主诉", "现病史", "既往史", "查体")),
    ("drug_package", ("说明书", "适应症", "规格", "贮藏", "批准文号")),
]

# (意图, 单据类型) → 下游链路标识。旁路 A 只走检索→推理→报告（无抽取、无归一）
_TASK_TYPE: dict[str, str] = {
    "knowledge_qa": "retrieve_only",
    "report_interpret": "full_pipeline",
    "medication_consult": "full_pipeline",
}


def classify_intent(question: str, has_image: bool) -> str:
    """纯知识问答必须「无图」——有图时用户的诉求默认是解读这张单子。"""
    text = question or ""
    for intent, keywords in _INTENT_RULES:
        if any(word in text for word in keywords):
            # 有图却说「什么是…」：仍按报告解读处理，但任务类型会在后续节点体现
            if intent == "knowledge_qa" and has_image:
                continue
            return intent
    if not has_image:
        return "knowledge_qa"
    return "report_interpret"


def classify_doc_type(question: str, image_refs: list[str] | None = None) -> str:
    """单据类型判定：问题文本 + 文件名线索都要用上。

    用户常只上传 ct.png 而不说明类型，文件名往往是最可靠的提示。
    """
    text = ((question or "") + " " + " ".join(image_refs or [])).lower()
    for doc_type, keywords in _DOC_RULES:
        if any(word.lower() in text for word in keywords):
            return doc_type
    # 有图但无法判定：不猜具体类型，交给 ③ 用通用模板抽取并在 missing 里标注
    return "unknown"


def build_task_type(intent: str, doc_type: str) -> str:
    """链路标识：知识问答只要检索；单据类型未知时走通用模板，其余走完整链路。"""
    if intent == "knowledge_qa":
        return _TASK_TYPE["knowledge_qa"]
    if doc_type == "unknown":
        return "full_pipeline_generic"
    return _TASK_TYPE.get(intent, "full_pipeline")


async def triage_node(state: AgentState) -> dict[str, Any]:
    """返回增量：intent / doc_type / task_type（重分诊时额外返回 budget）。"""
    question = (state.get("question") or "").strip()
    image_refs = state.get("image_refs") or []
    has_image = bool(image_refs)

    # 无图又无问题，网关没拦住，这里直接判为致命错误，避免空转整条链路
    if not has_image and not question:
        raise SchemaValidationError("缺少输入：既没有图片也没有提问")

    intent = classify_intent(question, has_image)
    doc_type = classify_doc_type(question, state.get("image_refs") or [])
    task_type = build_task_type(intent, doc_type)

    updates: dict[str, Any] = {
        "intent": intent,
        "doc_type": doc_type,
        "task_type": task_type,
        "node_visits": ["triage"],
    }

    # 第二次进入 = 重分诊，扣掉唯一的那次额度
    if "triage" in (state.get("node_visits") or []):
        ok, new_budget = spend(state, BudgetKind.TRIAGE)
        updates["budget"] = new_budget
        log.info("triage.retriage", extra={"doc_type": doc_type, "budget_ok": ok})

    log.info(
        "triage.done",
        extra={"intent": intent, "doc_type": doc_type, "task_type": task_type, "has_image": has_image},
    )
    return updates


__all__ = [
    "triage_node", "classify_intent", "classify_doc_type", "build_task_type",
]
