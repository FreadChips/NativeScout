"""规划节点：把 brief 拆成多路子查询（query expansion / decomposition）。

为什么需要规划？单条拼接查询（"serum unboxing review glowing skin"）会让 BM25 的词权重互相稀释，
向量也会被拉到一个折中点；拆成「每种形式一路 + 一路语义角度 + 一路相关形式」并行检索再合并，召回明显更高
（见评测里 full vs no_planner）。
"""
from __future__ import annotations

from adagent.taxonomy import CATEGORIES, FORMATS, PRODUCTS, RELATED_FORMATS

REGULATED = {"serum", "sunscreen", "foundation", "lipstick", "protein_powder", "protein_bar"}


def recommended_skills(brief: dict) -> list[str]:
    s = []
    if brief.get("prefer_authentic") or brief.get("min_followers") or brief.get("max_followers"):
        s.append("creator_vetting")
    if brief.get("product") in REGULATED:
        s.append("brand_safety_audit")
    if brief.get("intent_type") == "trend":
        s.append("trend_scout")
    return s


SMALL_SPACE = 60   # 硬过滤后候选 ≤ 60 条视为小搜索空间


def rule_plan(brief: dict, available_skills: list[str] | None = None, search_space: int | None = None) -> dict:
    """search_space：硬过滤后的候选数（规划前的廉价探测）。
    迭代记录：评测发现在小搜索空间里，语义角度/相关形式这些扩展查询只会引入干扰项（no_planner 反而更好），
    所以改成自适应——小空间只做「每种形式一路」的聚焦查询，大空间才做完整扩展。见 docs/ITERATION_LOG.md。"""
    fmts = brief.get("formats") or []
    kw = " ".join(brief.get("keywords_en") or [])
    P = PRODUCTS.get(brief.get("product") or "")
    small = search_space is not None and search_space <= SMALL_SPACE
    subq: list[str] = []
    if P:
        base = P["name"]
        alt = next((s for s in P["en"] if s != base), base)
        for f in fmts[:3]:
            subq.append(f"{base} {FORMATS[f]['search_terms'][0]}")
        if not fmts:
            subq.append(f"{base} honest review")
        if not small:
            subq.append(f"{alt} {P['benefit']}")
            if len(fmts) == 1 and RELATED_FORMATS.get(fmts[0]):
                subq.append(f"{base} {FORMATS[RELATED_FORMATS[fmts[0]][0]]['search_terms'][0]}")
    elif brief.get("category"):
        cat = CATEGORIES[brief["category"]]
        terms = " ".join(cat["en"][:2])
        for f in fmts[:2] or ["review"]:
            subq.append(f"{terms} {FORMATS[f]['search_terms'][0]}")
        subq.append(f"{terms} must have")
    if kw and subq:
        subq[0] = f"{subq[0]} {kw}"
    subq = list(dict.fromkeys(q.strip() for q in subq if q.strip()))[:4]
    skills = [s for s in recommended_skills(brief) if available_skills is None or s in available_skills]
    space = (f"search space {search_space} ({'small: focused queries only' if small else 'large: expanded angles'}); "
             if search_space is not None else "")
    strategy = (space + f"Run {len(subq)} parallel searches with the brief's hard constraints as filters; "
                + ("load " + ", ".join(skills) + " and follow it; " if skills else "")
                + "rerank by brief fit + ad value with creator diversity, then submit.")
    return {"subqueries": subq, "strategy": strategy, "skills": skills}


def naive_query(brief: dict) -> str:
    """single-agent 基线：把所有关键词拼成一条查询。"""
    P = PRODUCTS.get(brief.get("product") or "")
    parts = [P["name"] if P else " ".join(CATEGORIES.get(brief.get("category") or "", {}).get("en", [])[:1])]
    parts += [FORMATS[f]["search_terms"][0] for f in brief.get("formats") or []]
    parts += brief.get("keywords_en") or []
    return " ".join(p for p in parts if p).strip() or "popular creator video"
