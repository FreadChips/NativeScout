"""Agent 运行时状态。

两个关键设计：
  1. SearchBrief —— 意图理解的结构化产物，是下游所有节点的「契约」。LLM 用 JSON Schema 约束输出，
     Harness 再做一次归一化/校验（非法枚举丢弃、数值钳制），不把脏数据传下去。
  2. ToolContext 里的「工作集」（candidate pool）—— 检索到的候选放在 LLM 上下文之外，
     模型只看到精简卡片 + id，需要细节再按 id 取（指针模式 / progressive disclosure）。
     这样上下文不随检索量线性膨胀，长任务也不会因为塞满上下文而退化。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from adagent.nlu import BRIEF_DEFAULTS
from adagent.taxonomy import CATEGORIES, FORMATS, PRODUCTS, REGIONS

if TYPE_CHECKING:
    from adagent.agent.memory import AdvertiserMemory
    from adagent.config import HarnessConfig
    from adagent.index.store import CreativeStore
    from adagent.observability.tracing import Tracer

BRIEF_SCHEMA = {
    "type": "object",
    "properties": {
        "intent_type": {"type": "string", "enum": ["search", "refine", "trend"],
                        "description": "refine = follow-up that modifies the previous brief; trend = asks what content works"},
        "category": {"type": "string", "enum": [""] + list(CATEGORIES)},
        "product": {"type": "string", "enum": [""] + list(PRODUCTS)},
        "formats": {"type": "array", "items": {"type": "string", "enum": list(FORMATS)}},
        "regions": {"type": "array", "items": {"type": "string", "enum": list(REGIONS)}},
        "min_followers": {"type": "integer", "description": "0 = no lower bound"},
        "max_followers": {"type": "integer", "description": "0 = no upper bound"},
        "product_visible": {"type": "boolean", "description": "advertiser requires the product to be clearly shown"},
        "has_cta": {"type": "boolean", "description": "advertiser requires an explicit purchase call-to-action"},
        "prefer_authentic": {"type": "boolean", "description": "advertiser stresses authentic / native feel"},
        "exclude_sponsored": {"type": "boolean"},
        "risk_tolerance": {"type": "string", "enum": ["strict", "moderate"]},
        "k": {"type": "integer", "description": "number of creatives to return, default 8"},
        "keywords_en": {"type": "array", "items": {"type": "string"}, "description": "extra descriptive English keywords"},
        "exclude_creators": {"type": "array", "items": {"type": "string"}},
        "needs_clarification": {"type": "boolean"},
        "clarifying_question": {"type": "string"},
        "language": {"type": "string", "enum": ["zh", "en"]},
    },
    "required": ["intent_type", "category", "product", "formats", "regions", "min_followers", "max_followers",
                 "product_visible", "has_cta", "prefer_authentic", "exclude_sponsored", "risk_tolerance", "k",
                 "keywords_en", "exclude_creators", "needs_clarification", "clarifying_question", "language"],
    "additionalProperties": False,
}


def normalize_brief(raw: dict) -> tuple[dict, list[str]]:
    """Harness 侧的防御性归一化：模型输出即便通过了 schema，也要做业务层校验。返回 (brief, 修正记录)。"""
    fixes: list[str] = []
    b = dict(BRIEF_DEFAULTS)
    b.update({k: v for k, v in (raw or {}).items() if k in BRIEF_DEFAULTS})
    if b["product"] and b["product"] not in PRODUCTS:
        fixes.append(f"drop unknown product {b['product']!r}")
        b["product"] = ""
    if b["product"]:
        cat = PRODUCTS[b["product"]]["category"]
        if b["category"] != cat:
            fixes.append(f"category {b['category']!r} -> {cat!r} (derived from product)")
            b["category"] = cat
    if b["category"] and b["category"] not in CATEGORIES:
        fixes.append(f"drop unknown category {b['category']!r}")
        b["category"] = ""
    b["formats"] = [f for f in b["formats"] if f in FORMATS]
    b["regions"] = [r for r in b["regions"] if r in REGIONS]
    b["k"] = max(3, min(20, int(b["k"] or 8)))
    lo, hi = int(b["min_followers"] or 0), int(b["max_followers"] or 0)
    if lo and hi and lo > hi:
        fixes.append("swap min/max followers")
        lo, hi = hi, lo
    b["min_followers"], b["max_followers"] = lo, hi
    if b["category"] and b["needs_clarification"] and b["intent_type"] != "trend":
        fixes.append("clarification not needed: category known")
        b["needs_clarification"] = False
    return b, fixes


def hard_filters(brief: dict) -> dict:
    """brief → 检索工具的硬过滤条件（地区 / 粉丝区间 / 风险容忍度等「不满足就算错」的约束）。"""
    f: dict = {"max_risk": "low" if brief.get("risk_tolerance", "strict") == "strict" else "medium"}
    if brief.get("category"):
        f["category"] = brief["category"]
    if brief.get("product"):
        f["product"] = brief["product"]
    if brief.get("regions"):
        f["regions"] = brief["regions"]
    if brief.get("min_followers"):
        f["min_followers"] = brief["min_followers"]
    if brief.get("max_followers"):
        f["max_followers"] = brief["max_followers"]
    if brief.get("product_visible"):
        f["product_visible"] = True
    if brief.get("has_cta"):
        f["has_cta"] = True
    if brief.get("exclude_sponsored"):
        f["exclude_sponsored"] = True
    if brief.get("exclude_creators"):
        f["exclude_creators"] = brief["exclude_creators"]
    return f


@dataclass
class ToolContext:
    store: "CreativeStore"
    config: "HarnessConfig"
    tracer: "Tracer"
    brief: dict | None = None
    memory: "AdvertiserMemory | None" = None
    exclude_ids: list[str] = field(default_factory=list)      # 会话里已经展示过的（refine 时由 harness 强制排除）
    pool: dict[str, dict] = field(default_factory=dict)       # 工作集：id -> {match, queries}
    seen_ids: set[str] = field(default_factory=set)           # 曾经返回给模型的 id（提交时防幻觉校验）
    profiles: dict[str, dict] = field(default_factory=dict)
    safety: dict[str, dict] = field(default_factory=dict)
    reranked: list[dict] = field(default_factory=list)
    loaded_skills: list[str] = field(default_factory=list)
    submitted: dict | None = None
    cache_scope: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
