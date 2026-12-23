"""⑦ 解读报告生成节点（claim 化）。

核心变化：报告不再是一段自由文本，而是 `claims[]` 的组装结果。
每条 claim 是一个**最小可校验单元**：一句人话 + 它引用了哪几条证据。

三条纪律：
1. **无支撑的 claim 不进报告**：`cites` 为空的断言连构造都不允许（schema 已拦），
   所以"编一句话再补引用"这种操作在结构上就做不了；
2. **引用用编号不用 chunk_id**：正文里写 `[1]`，尾部统一列出处，读者能对上；
3. **重写只改表述**：⑧ 打回时传入 `verification.unsupported_claims`，
   这里只把对应 claim 的措辞收敛成「证据不足」，不新增、不换证据。

双轨实现：
- **模板拼装**（`_build_*` + `_compose_text`）：纯规则，无 LLM 依赖，测试可复现；
- **LLM 润色**（`_llm_polish`）：把已定好的 claims 交给模型改写措辞。

LLM 的权限被刻意收窄到「只改 text」：条目、claim_id、cites、segment 归属全部由规则决定。
理由是结构一旦交给模型，⑧ 的引用校验与 ⑧→⑦ 的打回重写都会失效——
报告可以读起来不像模板，但"每句话能追到哪条证据"这件事必须由代码保证。

任何 LLM 失败都降级到模板（R2），并显式记录 `degraded`；
⑧ 打回重写的那一轮不再调 LLM，只收敛措辞，避免重复计费与引用漂移。
"""

from __future__ import annotations

from typing import Any

from app.agent.budget import BudgetKind, spend
from app.agent.state import AgentState
from app.core.config import get_settings
from app.core.errors import AppError, DegradableError, RetryableError
from app.core.logging import get_logger
from app.core.schemas import Claim, Section

log = get_logger("app.agent.nodes.report")

# 危急值标识：既是排版约定，也是安全信息，不允许被润色掉
_CRITICAL_MARK = "【危急值】"

_SECTION_TITLE = {
    Section.FINDING: "一、指标解读",
    Section.ADVICE: "二、综合建议",
    Section.CONTRAINDICATION: "三、禁忌提示",
}

# 建议类证据：section 命中这些词才用来生成「综合建议」
_ADVICE_SECTIONS = ("指征", "随访", "处理", "策略")
# 禁忌类证据
_CONTRA_SECTIONS = ("相互作用", "禁忌", "慎用")

_FLAG_CN = {"low": "偏低", "high": "偏高", "critical": "危急值"}


def _cite_numbers(chunk_ids: list[str], mapping: dict[str, str]) -> list[str]:
    """chunk_id → 引用编号。找不到映射的直接丢弃（宁可少引，不引错）。"""
    reverse = {cid: no for no, cid in mapping.items()}
    return [reverse[cid] for cid in chunk_ids if cid in reverse]


def _compose_text(item: dict[str, Any]) -> str:
    """把一条 hypothesis 写成一句人话。措辞只描述状态与证据指向，不下诊断。"""
    std = item.get("claim") or ""
    conclusion = item.get("conclusion") or ""
    if conclusion:
        return conclusion
    return f"{std}：现有证据不足以给出解释"


def _build_findings(state: dict[str, Any], mapping: dict[str, str]) -> list[Claim]:
    claims: list[Claim] = []
    fields = state.get("fields") or []

    # 危急值永远排第一条：它是这份报告最需要被看见的内容
    for item in fields:
        if item.get("flag") != "critical":
            continue
        std = item.get("std") or item.get("name")
        for hyp in state.get("hypotheses") or []:
            if std and std in (hyp.get("claim") or ""):
                cites = _cite_numbers(hyp.get("support_evidence") or [], mapping)
                if cites:
                    claims.append(Claim(
                        claim_id=f"{Section.FINDING.value}-critical-{len(claims)}",
                        section=Section.FINDING,
                        text=f"{_CRITICAL_MARK}{hyp.get('conclusion')}。该结果已标记为危急值，需立即结合临床处理。",
                        cites=cites,
                    ))
                break

    for hyp in state.get("hypotheses") or []:
        cites = _cite_numbers(hyp.get("support_evidence") or [], mapping)
        if not cites:
            continue  # 没有引用编号 = 没证据 = 不进报告
        if any(c.claim_id.startswith(f"{Section.FINDING.value}-critical") and hyp.get("claim") in c.text for c in claims):
            continue  # 已作为危急值提示输出过
        claims.append(Claim(
            claim_id=f"{Section.FINDING.value}-{len(claims)}",
            section=Section.FINDING,
            text=_compose_text(hyp),
            cites=cites,
        ))
    return claims


def _build_advice(state: dict[str, Any], mapping: dict[str, str]) -> list[Claim]:
    claims: list[Claim] = []
    for ev in state.get("evidence") or []:
        section = ev.get("section") or ""
        if not any(word in section for word in _ADVICE_SECTIONS):
            continue
        cites = _cite_numbers([ev.get("chunk_id")], mapping)
        if not cites:
            continue
        snippet = (ev.get("snippet") or "").strip()
        claims.append(Claim(
            claim_id=f"{Section.ADVICE.value}-{len(claims)}",
            section=Section.ADVICE,
            text=f"依据《{ev.get('source_file')}》{section}：{snippet}",
            cites=cites,
        ))
        if len(claims) >= 3:
            break
    return claims


def _build_contraindications(state: dict[str, Any], mapping: dict[str, str]) -> list[Claim]:
    meds = (state.get("ir") or {}).get("meds") or []
    if not meds:
        return []

    claims: list[Claim] = []
    for ev in state.get("evidence") or []:
        section = ev.get("section") or ""
        if not any(word in section for word in _CONTRA_SECTIONS):
            continue
        cites = _cite_numbers([ev.get("chunk_id")], mapping)
        if not cites:
            continue
        names = "、".join(m.get("name", "") for m in meds if m.get("name"))
        claims.append(Claim(
            claim_id=f"{Section.CONTRAINDICATION.value}-{len(claims)}",
            section=Section.CONTRAINDICATION,
            text=f"涉及用药（{names}）：{(ev.get('snippet') or '').strip()}",
            cites=cites,
        ))
        break
    return claims


def _apply_rewrite(claims: list[Claim], verification: dict[str, Any]) -> tuple[list[Claim], int]:
    """⑧ 打回重写：只收敛被点名 claim 的措辞，不改引用、不换证据。"""
    unsupported = set(verification.get("unsupported_claims") or [])
    if not unsupported:
        return claims, 0

    rewritten: list[Claim] = []
    changed = 0
    for claim in claims:
        if claim.claim_id not in unsupported:
            rewritten.append(claim)
            continue
        changed += 1
        rewritten.append(claim.model_copy(update={
            "text": f"{claim.text.split('：')[0]}：现有资料不足以下结论，建议结合临床判断或补充检查。",
        }))
    return rewritten, changed


def _render(claims: list[Claim], state: dict[str, Any]) -> str:
    """把 claims 拼成 markdown。脚注必须包含降级与区间来源，缺一不可。"""
    lines: list[str] = []
    for section in (Section.FINDING, Section.ADVICE, Section.CONTRAINDICATION):
        group = [c for c in claims if c.section is section]
        if not group:
            continue
        lines.append(f"## {_SECTION_TITLE[section]}")
        for claim in group:
            refs = "".join(f"[{no}]" for no in claim.cites)
            lines.append(f"- {claim.text}{refs}")
        lines.append("")

    # 出处：编号 → 文件 · 页码 · 章节
    mapping = (state.get("citation_map") or {}).get("mapping") or {}
    if mapping:
        lines.append("## 引用出处")
        for no, chunk_id in sorted(mapping.items(), key=lambda kv: int(kv[0])):
            ev = next((e for e in state.get("evidence") or [] if e.get("chunk_id") == chunk_id), None)
            if ev:
                lines.append(f"- [{no}] {ev.get('source_file')} · 第 {ev.get('page')} 页 · {ev.get('section')}")
        lines.append("")

    notes: list[str] = []
    for record in state.get("degraded") or []:
        notes.append(f"本次处理存在降级：{record.get('code')}（{record.get('layer')}）")
    if (state.get("citation_map") or {}).get("version", 1) > 1:
        notes.append("证据集在推理过程中更新过，引用编号以本次为准")
    notes.append("本报告由系统基于检索证据生成，仅供临床参考，不作为诊断依据")

    lines.append("---")
    for note in notes:
        lines.append(f"> {note}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# LLM 润色（只改措辞，结构不动）
# --------------------------------------------------------------------------
async def _llm_polish(claims: list[Claim], evidence: list[dict[str, Any]]) -> dict[str, str]:
    """让模型改写 claim 措辞，返回 `{claim_id: text}`。失败抛异常，由调用方降级到模板。"""
    from app.llm.client import get_llm
    from app.llm.prompts import build_report_messages

    llm = get_llm()
    messages = build_report_messages([c.model_dump() for c in claims], evidence)
    result = await llm.chat(messages, response_json=True, max_tokens=1536)
    if not result.json:
        raise DegradableError("LLM 报告输出无法解析 JSON", detail={"snippet": result.text[:120]})

    raw_list = result.json.get("claims")
    if not isinstance(raw_list, list):
        raise DegradableError("LLM 报告输出 claims 不是数组")

    texts: dict[str, str] = {}
    for raw in raw_list:
        if not isinstance(raw, dict):
            continue
        claim_id = str(raw.get("claim_id") or "").strip()
        text = str(raw.get("text") or "").strip()
        # 太短的疑似空话直接丢弃，宁可保留模板原话
        if claim_id and len(text) >= 4:
            texts[claim_id] = text
    return texts


def _apply_polish(claims: list[Claim], texts: dict[str, str]) -> tuple[list[Claim], int]:
    """把润色后的措辞贴回 claim：cites / claim_id / section 一律不动。"""
    polished: list[Claim] = []
    changed = 0
    for claim in claims:
        new_text = texts.get(claim.claim_id)
        if not new_text or new_text == claim.text:
            polished.append(claim)
            continue
        # 危急值前缀是安全信息，模型漏写就补回去
        if "-critical-" in claim.claim_id and _CRITICAL_MARK not in new_text:
            new_text = f"{_CRITICAL_MARK}{new_text}"
        changed += 1
        polished.append(claim.model_copy(update={"text": new_text}))
    return polished, changed


async def report_node(state: AgentState) -> dict[str, Any]:
    """返回增量：claims / report / node_visits（走 LLM 时额外含 budget / degraded）。"""
    settings = get_settings()
    mapping = (state.get("citation_map") or {}).get("mapping") or {}
    verification = state.get("verification")

    claims = [
        *_build_findings(state, mapping),
        *_build_advice(state, mapping),
        *_build_contraindications(state, mapping),
    ]

    updates: dict[str, Any] = {}
    degraded_record: dict[str, Any] | None = None
    via = "template"

    # 打回重写那轮不调 LLM：这轮只收敛措辞，重跑一遍会让引用编号跟着漂
    use_llm = settings.llm_provider != "stub" and bool(claims) and not verification
    if use_llm:
        ok, new_budget = spend(state, BudgetKind.LLM)
        updates["budget"] = new_budget
        if not ok:
            log.warning("report.llm_budget_exhausted")
        else:
            try:
                texts = await _llm_polish(claims, state.get("evidence") or [])
                claims, polished = _apply_polish(claims, texts)
                via = "llm"
                log.info("report.llm_polished", extra={"polished": polished, "claims": len(claims)})
            except (RetryableError, DegradableError, AppError) as exc:
                log.warning(
                    "report.llm_failed",
                    extra={"exc_type": type(exc).__name__, "snippet": str(exc)[:80]},
                )
                degraded_record = {
                    "node": "report",
                    "code": "llm_failed",
                    "layer": "R2",
                    "detail": {"exc_type": type(exc).__name__},
                }

    rewritten = 0
    if verification:
        claims, rewritten = _apply_rewrite(claims, verification)

    report = _render(claims, state)

    log.info(
        "report.done",
        extra={
            "via": via,
            "claims": len(claims),
            "finding": sum(1 for c in claims if c.section is Section.FINDING),
            "advice": sum(1 for c in claims if c.section is Section.ADVICE),
            "contra": sum(1 for c in claims if c.section is Section.CONTRAINDICATION),
            "rewritten": rewritten,
            "chars": len(report),
        },
    )

    updates.update(
        {
            "claims": [c.model_dump() for c in claims],
            "report": report,
            "node_visits": ["report"],
        }
    )
    if degraded_record:
        updates["degraded"] = [degraded_record]
    return updates


__all__ = ["report_node"]
