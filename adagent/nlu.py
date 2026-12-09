"""基于词典与规则的查询理解（RuleNLU）。

两个用途：
  1. Mock 模式下扮演「LLM 的意图理解能力」，让整套系统无需 API Key 即可离线跑通、评测可复现；
  2. 真实模式下作为降级方案：LLM 调用失败 / 超时 / 返回非法结构时，Harness 自动退化到规则解析，保证可用性。

输出与 LLM 意图模块完全相同的 SearchBrief 结构（见 agent/state.py 的 BRIEF_SCHEMA）。
"""
from __future__ import annotations

import re

from adagent.taxonomy import CATEGORIES, FORMATS, PRODUCTS, REGION_GROUPS, REGIONS
from adagent.text import contains_cjk

BRIEF_DEFAULTS: dict = dict(
    category="", product="", formats=[], regions=[], min_followers=0, max_followers=0,
    product_visible=False, has_cta=False, prefer_authentic=False, exclude_sponsored=False,
    risk_tolerance="strict", k=8, keywords_en=[], needs_clarification=False, clarifying_question="",
    intent_type="search", exclude_creators=[], language="zh",
)

_REFINE = ["再来", "换一批", "更多", "还有吗", "其他的", "别的", "another batch", "show more", "more like", "more options", "others"]
_TREND = ["趋势", "什么内容效果好", "爆款规律", "流行什么", "trend", "what's working", "what is working", "trending"]
_VISIBLE = ["产品露出", "露出明显", "产品特写", "展示产品", "product visible", "product clearly", "show the product", "product shot", "visible product"]
_CTA = ["购买引导", "带货", "引导下单", "行动号召", "转化引导", "call to action", "cta", "link in bio", "purchase intent", "drive sales"]
_AUTH = ["真实", "原生", "自然", "不做作", "authentic", "genuine", "organic", "native"]
_NO_SPONSOR = ["不要广告", "非商单", "没接过广告", "不要硬广", "no sponsored", "not sponsored", "non-sponsored", "organic only"]
_MODERATE = ["可以接受酒精", "酒精可以", "alcohol is fine", "alcohol ok", "alcohol is ok"]
_KEYWORDS = {"夏天": "summer", "夏季": "summer", "高级感": "aesthetic", "氛围感": "aesthetic", "温馨": "cozy", "治愈": "cozy",
             "aesthetic": "aesthetic", "summer": "summer", "cozy": "cozy", "luxury": "luxury", "budget": "budget"}
_UNIT = {"万": 10_000, "w": 10_000, "W": 10_000, "k": 1_000, "K": 1_000, "m": 1_000_000, "M": 1_000_000}
_NUM = r"(\d+(?:\.\d+)?)\s*(万|w|W|k|K|m|M)?"


def _has(text: str, words: list[str]) -> bool:
    low = text.lower()
    return any(w.lower() in low for w in words)


def _num(n: str, unit: str | None) -> int:
    return int(float(n) * _UNIT.get(unit or "", 1))


def _longest_matches(text: str, lexicon: list[tuple[str, str]]) -> list[str]:
    """在文本中做「最长匹配 + 不重叠」的词典匹配，返回命中的 key（按出现顺序去重）。
    lexicon: [(surface, key)]。英文按词边界大小写不敏感，中文按子串。"""
    spans = []
    for surface, key in lexicon:
        if contains_cjk(surface) or not surface.isascii():
            for m in re.finditer(re.escape(surface), text):
                spans.append((m.start(), m.end(), key))
        else:
            flags = 0 if surface.isupper() and len(surface) <= 3 else re.IGNORECASE  # US/UK/SEA 区分大小写
            for m in re.finditer(r"(?<![A-Za-z])" + re.escape(surface) + r"(?:s|es)?(?![A-Za-z])", text, flags):
                spans.append((m.start(), m.end(), key))
    spans.sort(key=lambda s: (-(s[1] - s[0]), s[0]))
    taken: list[tuple[int, int]] = []
    hits: list[tuple[int, str]] = []
    for s, e, key in spans:
        if any(not (e <= ts or s >= te) for ts, te in taken):
            continue
        taken.append((s, e))
        hits.append((s, key))
    out: list[str] = []
    for _, key in sorted(hits):
        if key not in out:
            out.append(key)
    return out


_PRODUCT_LEX = [(s, pid) for pid, p in PRODUCTS.items() for s in p["en"] + p["zh"]]
_CATEGORY_LEX = [(s, cid) for cid, c in CATEGORIES.items() for s in c["en"] + c["zh"]]
_FORMAT_LEX = [(s, fid) for fid, f in FORMATS.items() for s in f["en"] + f["zh"]]
_REGION_LEX = [(s, code) for code, r in REGIONS.items() for s in r["en"] + r["zh"]] + [(g, "group:" + g) for g in REGION_GROUPS]


def _parse_followers(text: str) -> tuple[int, int]:
    lo = hi = 0
    m = re.search(_NUM + r"\s*(?:粉丝?)?\s*(?:-|~|到|至|to)\s*" + _NUM, text)
    if m and (m.group(2) or m.group(4)):
        unit = m.group(4) or m.group(2)
        lo, hi = _num(m.group(1), m.group(2) or unit), _num(m.group(3), unit)
    for m in re.finditer(_NUM + r"\s*(?:粉丝|粉|followers)?\s*(以上|起|\+)", text):
        if m.group(2):
            lo = _num(m.group(1), m.group(2))
    for m in re.finditer(r"(?:over|more than|above|at least)\s*" + _NUM, text, re.IGNORECASE):
        if m.group(2):
            lo = _num(m.group(1), m.group(2))
    for m in re.finditer(_NUM + r"\s*(?:粉丝|粉|followers)?\s*(以下|以内|内)", text):
        if m.group(2):
            hi = _num(m.group(1), m.group(2))
    for m in re.finditer(r"(?:under|below|less than|fewer than|up to|不超过)\s*" + _NUM, text, re.IGNORECASE):
        if m.group(2):
            hi = _num(m.group(1), m.group(2))
    low = text.lower()
    if not lo and not hi:
        if _has(text, ["头部", "大达人", "macro", "mega", "top creators", "big creators"]):
            lo = 500_000
        elif _has(text, ["腰部", "mid-tier", "mid tier"]):
            lo, hi = 50_000, 500_000
        elif _has(text, ["尾部", "素人", "小达人", "small creators", "nano"]):
            hi = 50_000
        elif "micro" in low:
            hi = 100_000
    elif _has(text, ["mid-tier", "mid tier", "腰部"]) and not lo:
        lo = 50_000
    elif _has(text, ["头部", "macro"]) and not lo:
        lo = 500_000
    return lo, hi


def parse_query(text: str, prev: dict | None = None) -> dict:
    lang = "zh" if contains_cjk(text) else "en"
    products = _longest_matches(text, _PRODUCT_LEX)
    product = products[0] if products else ""
    cats = _longest_matches(text, _CATEGORY_LEX)
    category = PRODUCTS[product]["category"] if product else (cats[0] if cats else "")
    formats = _longest_matches(text, _FORMAT_LEX)
    regions: list[str] = []
    for key in _longest_matches(text, _REGION_LEX):
        for code in (REGION_GROUPS[key[6:]] if key.startswith("group:") else [key]):
            if code not in regions:
                regions.append(code)
    lo, hi = _parse_followers(text)
    k_match = re.search(r"(\d+)\s*(?:个|条|支)|(?:top|find|give me|show me)\s*(\d+)", text, re.IGNORECASE)
    k = int(k_match.group(1) or k_match.group(2)) if k_match else 8
    excl = re.findall(r"(?:不要|排除|exclude|without|except)\s*(@[\w.]+)", text, re.IGNORECASE)

    has_modifier = bool(formats or regions or k_match or excl or any(_has(text, w) for w in (_VISIBLE, _CTA, _AUTH, _NO_SPONSOR))
                        or _has(text, ["粉丝", "达人", "followers", "creators"]))
    # 追问 = 有「再来/换一批」等标记，或者没提新产品但改了某个约束（地区、形式、粉丝量……）
    is_refine = bool(prev) and (_has(text, _REFINE) or (not product and not category and has_modifier))
    is_trend = _has(text, _TREND)
    brief = dict(BRIEF_DEFAULTS)
    if is_refine:
        brief.update({k2: (list(v) if isinstance(v, list) else v) for k2, v in prev.items() if k2 in BRIEF_DEFAULTS})
        brief["intent_type"] = "refine"
        if _has(text, ["粉丝少一点", "小一点的达人", "更小的达人", "smaller creators"]):
            brief["max_followers"], brief["min_followers"] = 100_000, 0
        if _has(text, ["粉丝多一点", "大一点的达人", "更大的达人", "bigger creators"]):
            brief["min_followers"], brief["max_followers"] = 200_000, 0
    else:
        brief["intent_type"] = "trend" if is_trend else "search"
    brief["language"] = lang
    if product:
        brief["product"], brief["category"] = product, category
    elif category and not is_refine:
        brief["category"] = category
    if formats:
        brief["formats"] = formats
    if regions:
        brief["regions"] = regions
    if lo or hi:
        brief["min_followers"], brief["max_followers"] = lo, hi
    if k_match:
        brief["k"] = max(3, min(20, k))
    for flag, words in (("product_visible", _VISIBLE), ("has_cta", _CTA), ("prefer_authentic", _AUTH),
                        ("exclude_sponsored", _NO_SPONSOR)):
        if _has(text, words):
            brief[flag] = True
    if _has(text, _MODERATE):
        brief["risk_tolerance"] = "moderate"
    if excl:
        brief["exclude_creators"] = sorted(set(brief["exclude_creators"]) | set(excl))
    brief["keywords_en"] = sorted({v for k2, v in _KEYWORDS.items() if k2.lower() in text.lower()} | set(brief["keywords_en"] if is_refine else []))
    if not brief["category"] and brief["intent_type"] != "refine":
        brief["needs_clarification"] = True
        brief["clarifying_question"] = (
            "想推广什么产品或品类？目标市场（地区）和偏好的内容形式（如开箱 / 测评 / 教程）分别是什么？" if lang == "zh" else
            "What product or category are you promoting, which markets should we target, and which content formats "
            "do you prefer (e.g. unboxing, review, tutorial)?")
    return brief
