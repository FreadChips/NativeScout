"""LLM-as-Judge：对「整份结果 + 理由 + 总结」做主观质量评分，补充基于标签的客观指标。

使用要点：
  * 评分标准写成可操作的 rubric，并要求先给理由再给分（这里用结构化输出约束字段）；
  * 裁判模型最好与被测模型解耦，或至少用不同 prompt；
  * 需要校准：抽样人工标注，计算裁判与人工的一致性（如 Spearman / Cohen's kappa），一致性不够就不能作为决策依据；
  * 只在接入真实 LLM 时有意义 —— Mock 模式下跳过。
"""
from __future__ import annotations

import json

from adagent.llm.base import LLMClient, SystemBlock, user_message

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "relevance": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "constraint_adherence": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "explanation_quality": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "rationale": {"type": "string"},
    },
    "required": ["rationale", "relevance", "constraint_adherence", "explanation_quality"],
    "additionalProperties": False,
}

JUDGE_SYSTEM = """You evaluate an ad-creative search agent. Given the advertiser request and the returned shortlist
(cards with tags + the agent's reasons + summary), rate:
- relevance (1-5): do the creatives match the requested product, format and angle?
- constraint_adherence (1-5): markets, follower bounds, brand safety, product visibility / CTA when requested;
- explanation_quality (1-5): are the reasons specific, grounded in the data and useful to a media buyer?
Write the rationale first, then the scores. Be strict: 5 means you would ship it to the client as-is."""


async def judge(llm: LLMClient, query: str, items: list[dict], summary: str) -> dict:
    compact = [{"id": i["id"], "creator": i["creator"]["handle"], "region": i["creator"]["region"],
                "followers": i["creator"]["followers"], "tags": i["tags"], "risk": i["safety"]["tier"],
                "caption": i["caption"][:100], "reason": i.get("reason", "")} for i in items]
    resp = await llm.complete(system=[SystemBlock(JUDGE_SYSTEM, cache=True)], purpose="judge", json_schema=JUDGE_SCHEMA,
                              messages=[user_message(f"<request>{query}</request>\n<summary>{summary}</summary>\n"
                                                     f"<shortlist>{json.dumps(compact, ensure_ascii=False)}</shortlist>")],
                              max_tokens=4000)
    return resp.parsed or {}
