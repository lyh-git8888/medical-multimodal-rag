"""提示词模板：reason / report / verify / rewrite。

纪律：
- 系统提示（`_SYSTEM_*`）是角色与规则，不随上下文变；
- 用户提示（`build_*_messages` 产出）用 JSON 结构化上下文（字段 / 证据 / hypotheses），
  模型输出也要求 JSON——这样才能干净 parse；
- 所有模板里都显式要求「只做抄录/组织，不做推断」，避免模型补没被证据支持的话；
- `<scene=xxx>` 标记 StubLLM 用来返回对应形状，真模型会忽略它（OpenAI Chat 协议下不影响）。
"""

from __future__ import annotations

from typing import Any

# --------------------------------------------------------------------------
# 通用系统提示
# --------------------------------------------------------------------------

_SYSTEM_CORE = """你是一名严谨的医疗信息结构化助手。只做抄录、比对、组织工作，绝不做诊断、推断或补全。

规则：
1. 只输出一个 JSON 对象，不要 Markdown 解释、不要前后缀；
2. 看不清或证据里没提到的字段直接省略，禁止猜测；
3. 置信度（confidence）是对"输出里每个条目都有依据"的自估，不是对临床结论的信心；
4. 所有结论必须能追溯到引用编号（evidence_id）。"""


# --------------------------------------------------------------------------
# ⑥ reason：指标 → hypotheses
# --------------------------------------------------------------------------

_SYSTEM_REASON = _SYSTEM_CORE + """
你的任务：对每个异常指标（flag=low/high/critical），给出一条可被校验的假设。
每条假设必须：
- claim：一句话的断言（如"血红蛋白偏低"）
- evidence_id：引用的证据编号（数组，可为空）
- confidence：0~1
- missing_evidence：若当前证据不足以支撑假设，列出需要补查的 query（数组，可为空）

如果没有任何异常指标，返回 hypotheses=[]。"""


def build_reason_messages(
    fields: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    single_pass: bool,
) -> list[dict[str, str]]:
    abnormal = [f for f in fields if f.get("flag") in ("low", "high", "critical")]
    user_payload = {
        "<scene=reason>": None,
        "task": "对异常指标生成可校验假设",
        "fields_abnormal": [
            {
                "std": f.get("std"),
                "name": f.get("name"),
                "flag": f.get("flag"),
                "value": f.get("value"),
                "unit": f.get("unit"),
                "ref_range": (f.get("ref_range") or {}).get("raw"),
            }
            for f in abnormal
        ],
        "evidence_pool": [
            {
                "evidence_id": str(ev.get("evidence_id") or ev.get("chunk_id") or i + 1),
                "source": ev.get("source_file"),
                "section": ev.get("section"),
                "snippet": (ev.get("snippet") or "")[:200],
            }
            for i, ev in enumerate(evidence)
        ],
        "mode": "single_pass" if single_pass else "multi_pass",
        "output_schema": {
            "hypotheses": [
                {
                    "claim": "一句话断言",
                    "conclusion": "一句话带数据的表述",
                    "confidence": 0.0,
                    "evidence_id": ["1"],
                    "missing_evidence": ["补查 query"],
                }
            ]
        },
    }
    return [
        {"role": "system", "content": _SYSTEM_REASON},
        {"role": "user", "content": _to_json(user_payload)},
    ]


# --------------------------------------------------------------------------
# ⑦ report：claim 表述润色（结构由规则定，模型只改措辞）
# --------------------------------------------------------------------------

_SYSTEM_REPORT = _SYSTEM_CORE + """
你的任务：把已经定好的 claim 改写成医生读得懂的表述。

- 只改 text：claim_id、cites、条目数量一律不许改，也不许新增或删除条目；
- 保留全部数值、单位与参考区间，不得换成更模糊的说法；
- 不得引入 evidence 里没有出现过的信息；
- 以「【危急值】」开头的条目必须保留该前缀；
- 某条已经足够清楚时，原样返回该条的 text。
"""


def build_report_messages(
    claims: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
) -> list[dict[str, str]]:
    payload = {
        "<scene=report>": None,
        "task": "润色 claim 表述：只改 text，不改结构与引用",
        "claims": [
            {
                "claim_id": c.get("claim_id"),
                "section": getattr(c.get("section"), "value", c.get("section")),
                "text": c.get("text"),
                "cites": [str(no) for no in (c.get("cites") or [])],
            }
            for c in claims
        ],
        "evidence_pool": [
            {
                "evidence_id": str(ev.get("evidence_id") or ev.get("chunk_id") or i + 1),
                "source": ev.get("source_file"),
                "section": ev.get("section"),
                "snippet": (ev.get("snippet") or "")[:180],
            }
            for i, ev in enumerate(evidence)
        ],
        "output_schema": {
            "claims": [{"claim_id": "finding-0", "text": "改写后的一句话"}]
        },
    }
    return [
        {"role": "system", "content": _SYSTEM_REPORT},
        {"role": "user", "content": _to_json(payload)},
    ]


# --------------------------------------------------------------------------
# ⑧ verify：claim × evidence → per_claim + support_ratio
# --------------------------------------------------------------------------

_SYSTEM_VERIFY = _SYSTEM_CORE + """
你的任务：评估每条 claim 被 evidence 支撑的程度。

- supported：证据里有明确支撑 → true；矛盾或无提及 → false
- score：0.0~1.0，支撑程度自估
- support_ratio：supported 的 claim 数 / 总 claim 数

只返回 per_claim 数组和 support_ratio。
"""


def build_verify_messages(
    claims: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
) -> list[dict[str, str]]:
    payload = {
        "<scene=verify>": None,
        "claims": [{"claim_id": c.get("claim_id"), "text": c.get("text")} for c in claims],
        "evidence_pool": [
            {
                "evidence_id": str(ev.get("evidence_id") or ev.get("chunk_id") or i + 1),
                "source": ev.get("source_file"),
                "section": ev.get("section"),
                "snippet": (ev.get("snippet") or "")[:200],
            }
            for i, ev in enumerate(evidence)
        ],
        "output_schema": {
            "per_claim": [
                {"claim_id": "xxx", "supported": True, "score": 0.0}
            ],
            "support_ratio": 0.0,
        },
    }
    return [
        {"role": "system", "content": _SYSTEM_VERIFY},
        {"role": "user", "content": _to_json(payload)},
    ]


# --------------------------------------------------------------------------
# rewrite（⑧ 打回时改 claim 措辞）
# --------------------------------------------------------------------------

_SYSTEM_REWRITE = _SYSTEM_CORE + """
你的任务：把 unsupported 的 claim 改写为"证据不足"措辞，**不新增证据、不换 claim_id**。

- 保留 claim_id 不变
- 把 text 改成 "原文证据不足：原结论" 这样的收敛句式
- confidence 降到 ≤ 0.4
- 不改 supported（仍然 false）
"""


def build_rewrite_messages(
    unsupported: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
) -> list[dict[str, str]]:
    payload = {
        "<scene=report>": None,
        "task": "rewrite_unsupported_claims",
        "unsupported": [
            {"claim_id": c.get("claim_id"), "text": c.get("text")} for c in unsupported
        ],
        "evidence_pool": [
            {
                "evidence_id": str(ev.get("evidence_id") or ev.get("chunk_id") or i + 1),
                "section": ev.get("section"),
                "snippet": (ev.get("snippet") or "")[:180],
            }
            for i, ev in enumerate(evidence)
        ],
        "output_schema": {
            "claims": [
                {"claim_id": "xxx", "text": "收敛后的措辞", "confidence": 0.3}
            ]
        },
    }
    return [
        {"role": "system", "content": _SYSTEM_REWRITE},
        {"role": "user", "content": _to_json(payload)},
    ]


# --------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------

def _to_json(obj: Any) -> str:
    import json as _json
    return _json.dumps(obj, ensure_ascii=False, indent=2, default=str)


__all__ = [
    "build_reason_messages",
    "build_report_messages",
    "build_rewrite_messages",
    "build_verify_messages",
]
