"""面向「素材搜索与投放」场景的 Agent 工具集。

工具设计原则（这些描述就是模型读到的「API 文档」，写得好坏直接影响任务完成质量）：
  * 粒度：一个工具 = 一个清晰的业务动作；批量参数（ids/handles 列表）减少往返；
  * 返回：精简、可直接决策的字段（卡片），细节按需再取（get_creative_detail）；
  * 约束分层：模型负责传业务过滤条件；会话已展示内容、广告主屏蔽名单等「模型看不到的约束」由工具层强制注入；
  * 防幻觉：submit_results 只接受本次会话真实检索到过的 id。
"""
from __future__ import annotations

import json
import statistics
from collections import Counter, OrderedDict, defaultdict

from adagent.config import HarnessConfig
from adagent.index.store import CreativeStore, SearchFilters
from adagent.mining.safety import deep_check
from adagent.mining.scoring import engagement_rate
from adagent.observability.tracing import METRICS
from adagent.taxonomy import CATEGORIES, FORMATS, HOOKS, PRODUCTS, REGIONS, RELATED_FORMATS
from adagent.tools.base import Tool, ToolError, ToolRegistry
from adagent.tools.skills import Skill

FILTERS_SCHEMA = {
    "type": "object",
    "description": "Structured filters. Put HARD constraints here (market, follower range, risk). Formats are usually better "
                   "expressed in the query text unless the advertiser is strict about them.",
    "properties": {
        "category": {"type": "string", "enum": list(CATEGORIES)},
        "product": {"type": "string", "enum": list(PRODUCTS)},
        "formats": {"type": "array", "items": {"type": "string", "enum": list(FORMATS)}},
        "regions": {"type": "array", "items": {"type": "string", "enum": list(REGIONS)}, "description": "creator market codes"},
        "min_followers": {"type": "integer", "minimum": 0},
        "max_followers": {"type": "integer", "minimum": 0},
        "product_visible": {"type": "boolean"},
        "has_cta": {"type": "boolean"},
        "max_risk": {"type": "string", "enum": ["none", "low", "medium"],
                     "description": "fast text-only safety label; 'low' for strict advertisers"},
        "exclude_sponsored": {"type": "boolean"},
        "exclude_ids": {"type": "array", "items": {"type": "string"}},
        "exclude_creators": {"type": "array", "items": {"type": "string"}},
    },
    "additionalProperties": False,
}


def card(item: dict, match: float | None = None) -> dict:
    """返回给模型的精简卡片：一条约 60 token。"""
    t = item["tags"]
    c = {"id": item["id"], "creator": item["creator"]["handle"], "followers": item["creator"]["followers"],
         "region": item["creator"]["region"], "product": t["product"], "format": t["format"] or "unknown",
         "hook": t["hook"] or "unknown", "visible": t["product_visible"], "cta": t["has_cta"], "sponsored": t["sponsored"],
         "risk": item["safety"]["tier"], "ad_score": item["ad_score"], "snippet": item["caption"].split(" #")[0][:80]}
    if match is not None:
        c["match"] = match
    return c


_SEARCH_CACHE: OrderedDict = OrderedDict()


def _cached_search(store: CreativeStore, query: str, f: SearchFilters, top_k: int, mode: str):
    key = (id(store), query, json.dumps(f.to_dict(), sort_keys=True), top_k, mode)
    if key in _SEARCH_CACHE:
        _SEARCH_CACHE.move_to_end(key)
        METRICS.incr("retrieval.cache_hit")
        return _SEARCH_CACHE[key]
    METRICS.incr("retrieval.cache_miss")
    out = store.search(query, f, top_k=top_k, mode=mode)
    _SEARCH_CACHE[key] = out
    if len(_SEARCH_CACHE) > 2048:
        _SEARCH_CACHE.popitem(last=False)
    return out


def build_registry(store: CreativeStore, config: HarnessConfig, skills: dict[str, Skill]) -> ToolRegistry:
    by_handle: dict[str, list[dict]] = defaultdict(list)
    for it in store.items:
        by_handle[it["creator"]["handle"]].append(it)
    max_fused = (2 if config.retrieval_mode == "hybrid" else 1) / (store.rrf_k + 1)

    def k_of(ctx) -> int:
        return int((ctx.brief or {}).get("k") or 8)

    # ------------------------------------------------------------------ search_creatives
    def search(args: dict, ctx) -> dict:
        f = SearchFilters.from_dict(args.get("filters"))
        enforced = {}
        if ctx.exclude_ids:
            f.exclude_ids = sorted(set(f.exclude_ids) | set(ctx.exclude_ids))
            enforced["exclude_already_shown"] = len(ctx.exclude_ids)
        if ctx.memory is not None and config.use_memory:
            p = ctx.memory.profile
            if p.blocked_creators:
                f.exclude_creators = sorted(set(f.exclude_creators) | set(p.blocked_creators))
                enforced["blocked_creators"] = p.blocked_creators
            if p.disliked:
                f.exclude_ids = sorted(set(f.exclude_ids) | set(p.disliked))
                enforced["disliked_creatives"] = len(p.disliked)
        top_k = int(args.get("top_k") or config.search_top_k)
        hits, n = _cached_search(store, args["query"], f, top_k, config.retrieval_mode)
        results = []
        for h in hits:
            match = round(min(1.0, h.score / max_fused), 3)
            rec = ctx.pool.setdefault(h.id, {"match": 0.0, "queries": []})
            rec["match"] = max(rec["match"], match)
            rec["queries"].append(args["query"])
            ctx.seen_ids.add(h.id)
            results.append(card(store.by_id[h.id], match))
        shown_filters = {k: (f"<{len(v)} ids>" if k == "exclude_ids" else v) for k, v in f.to_dict().items()}
        return {"query": args["query"], "filters": shown_filters, "harness_enforced": enforced, "matched_after_filters": n,
                "returned": len(results), "working_set_size": len(ctx.pool), "results": results}

    # ------------------------------------------------------------------ get_creative_detail
    def detail(args: dict, ctx) -> list[dict]:
        out = []
        for cid in args["ids"]:
            it = store.by_id.get(cid)
            if not it:
                out.append({"id": cid, "error": "not found"})
                continue
            ctx.seen_ids.add(cid)
            out.append({**card(it), "caption": it["caption"], "transcript": it["transcript"][:320], "frames": it["frames"],
                        "stats": it["stats"], "score_breakdown": it["score_breakdown"], "safety_fast": it["safety"],
                        "creator_profile": {k: it["creator"][k] for k in ("tier", "authenticity", "audience", "brand_deals_90d")}})
        return out

    # ------------------------------------------------------------------ get_creator_profile
    def profile(args: dict, ctx) -> list[dict]:
        out = []
        for h in args["handles"]:
            items = by_handle.get(h)
            if not items:
                out.append({"handle": h, "error": "creator not found in library"})
                continue
            c = items[0]["creator"]
            ers = [engagement_rate(i["stats"]) for i in items]
            prof = {"handle": h, "followers": c["followers"], "tier": c["tier"], "region": c["region"], "niche": c["niche"],
                    "authenticity": c["authenticity"], "brand_deals_90d": c["brand_deals_90d"], "verified": c["verified"],
                    "audience": c["audience"], "creatives_in_library": len(items),
                    "median_engagement": round(statistics.median(ers), 4),
                    "avg_ad_score": round(statistics.mean(i["ad_score"] for i in items), 1)}
            ctx.profiles[h] = prof
            out.append(prof)
        return out

    # ------------------------------------------------------------------ check_brand_safety
    def safety(args: dict, ctx) -> list[dict]:
        tol = args.get("risk_tolerance") or (ctx.brief or {}).get("risk_tolerance", "strict")
        out = []
        for cid in args["ids"]:
            it = store.by_id.get(cid)
            if not it:
                out.append({"id": cid, "error": "not found"})
                continue
            r = deep_check(it["caption"], it["transcript"], it["frames"])
            ok = r["tier"] in ("none", "low") if tol == "strict" else set(r["issues"]) <= {"alcohol", "engagement_bait"}
            res = {"id": cid, "tier": r["tier"], "issues": r["issues"], "pass": ok, "fast_label_was": it["safety"]["tier"]}
            ctx.safety[cid] = res
            out.append(res)
        return out

    # ------------------------------------------------------------------ analyze_trends
    def trends(args: dict, ctx) -> dict:
        seg = store.segment(args["category"], args.get("regions") or None)
        if not seg:
            raise ToolError("no creatives in this segment")

        def agg(key) -> list[dict]:
            groups = defaultdict(list)
            for it in seg:
                groups[key(it)].append(it)
            rows = [{"value": k, "count": len(v), "avg_ad_score": round(statistics.mean(i["ad_score"] for i in v), 1),
                     "avg_completion": round(statistics.mean(i["stats"]["completion_rate"] for i in v), 3)}
                    for k, v in groups.items() if k and len(v) >= 2]
            return sorted(rows, key=lambda r: -r["avg_ad_score"])[:6]

        tags = Counter(t for it in seg for t in it["hashtags"] if t not in ("fyp", "foryou", "viral", "ad", "sponsored"))
        return {"segment": {"category": args["category"], "regions": args.get("regions") or "all", "creatives": len(seg)},
                "formats": agg(lambda i: i["tags"]["format"]), "hooks": agg(lambda i: i["tags"]["hook"]),
                "products": agg(lambda i: i["tags"]["product"]), "top_hashtags": [t for t, _ in tags.most_common(8)]}

    # ------------------------------------------------------------------ rerank_candidates
    def rerank(args: dict, ctx) -> dict:
        brief = args.get("criteria") or ctx.brief or {}
        ids = [i for i in (args.get("ids") or list(ctx.pool)) if i in store.by_id]
        top_n = int(args.get("top_n") or k_of(ctx) + 4)
        dropped = {i: "failed deep brand-safety check" for i in ids if ctx.safety.get(i, {}).get("pass") is False}
        ids = [i for i in ids if i not in dropped]
        if not ids:
            raise ToolError("no eligible candidates to rerank")
        want_fmt = brief.get("formats") or []
        related = {r for f in want_fmt for r in RELATED_FORMATS.get(f, [])}
        # 相关性取各路子查询 match 的 max。（迭代记录：试过对各路名次做 RRF 累加（RAG-Fusion），评测反而下降，已回滚）
        scored, comps = {}, {}
        for cid in ids:
            it = store.by_id[cid]
            t = it["tags"]
            rel = ctx.pool.get(cid, {}).get("match", 0.3)
            f_prod = 1.0 if not brief.get("product") or t["product"] == brief["product"] else 0.0
            # 缺失 ≠ 负样本：形式没识别出来（""）是「不确定」，应高于「确定不匹配」的相关形式。
            # （迭代记录：baseline 把未识别当 0 分，导致规划召回来的相关形式挤掉了真正相关的内容，见 reports/iteration0_baseline.md）
            if want_fmt:
                f_fmt = 1.0 if t["format"] in want_fmt else 0.5 if not t["format"] else 0.3 if t["format"] in related else 0.0
            else:
                f_fmt = 0.6
            f_vis = (1.0 if t["product_visible"] else 0.0) if brief.get("product_visible") else 0.5 + 0.5 * t["product_visible"]
            f_cta = (1.0 if t["has_cta"] else 0.0) if brief.get("has_cta") else 0.7 + 0.3 * t["has_cta"]
            fit = 0.35 * f_prod + 0.35 * f_fmt + 0.15 * f_vis + 0.15 * f_cta
            boost = ctx.memory.boost(it) if (ctx.memory is not None and config.use_memory) else 0.0
            auth_w = 0.7 if brief.get("prefer_authentic") else 0.5
            pref = auth_w * it["creator"]["authenticity"] + (0.8 - auth_w) * (not t["sponsored"]) + 0.2 * boost
            s = 0.30 * rel + 0.35 * fit + 0.25 * it["ad_score"] / 100 + 0.10 * pref
            scored[cid] = s
            comps[cid] = {"relevance": round(rel, 2), "brief_fit": round(fit, 2), "ad_value": round(it["ad_score"] / 100, 2),
                          "preference": round(pref, 2), "memory_boost": round(boost, 2)}
        ranked = _mmr(ids, scored, store, top_n)
        out = []
        for cid in ranked:
            it = store.by_id[cid]
            t = it["tags"]
            why = [FORMATS[t["format"]]["label"] if t["format"] else "形式未知"]
            if t["format"] in want_fmt:
                why.append("形式匹配")
            if t["product_visible"]:
                why.append("产品露出")
            if t["has_cta"]:
                why.append("含CTA")
            if t["hook"]:
                why.append(f"钩子:{HOOKS[t['hook']]}")
            why.append(f"广告分{it['ad_score']:.0f}")
            why.append(f"完播{it['stats']['completion_rate']:.0%}")
            if comps[cid]["memory_boost"] > 0:
                why.append("符合历史偏好")
            out.append({"id": cid, "score": round(scored[cid], 3), "components": comps[cid], "reason": "·".join(why),
                        **card(it, ctx.pool.get(cid, {}).get("match"))})
        ctx.reranked = out
        return {"ranked": out, "dropped": dropped, "considered": len(ids) + len(dropped),
                "method": "0.30·relevance + 0.35·brief_fit + 0.25·ad_value + 0.10·preference, then MMR (same creator / near-duplicate penalty)"}

    # ------------------------------------------------------------------ load_skill
    def load_skill(args: dict, ctx) -> str:
        s = skills.get(args["name"])
        if not s:
            raise ToolError(f"unknown skill; available: {list(skills)}")
        if s.name not in ctx.loaded_skills:
            ctx.loaded_skills.append(s.name)
        return f"# Skill: {s.name}\n{s.body}"

    # ------------------------------------------------------------------ submit_results
    def submit(args: dict, ctx) -> dict:
        items = args["items"]
        problems = []
        ids = [x["id"] for x in items]
        if len(ids) != len(set(ids)):
            problems.append("duplicate ids in submission")
        for cid in ids:
            if cid not in store.by_id:
                problems.append(f"{cid}: does not exist")
            elif cid not in ctx.seen_ids:
                problems.append(f"{cid}: was never returned by a tool in this session — only submit retrieved ids")
        if len(ids) > max(20, k_of(ctx)):
            problems.append(f"too many items ({len(ids)}); submit at most {k_of(ctx)}")
        if problems:
            raise ToolError("submission rejected:\n- " + "\n- ".join(problems))
        ctx.submitted = {"items": items, "summary": args.get("summary", "")}
        return {"status": "accepted", "count": len(items)}

    tools = [
        Tool("search_creatives",
             "Hybrid search (BM25 + embeddings, RRF fusion) over the library of mined native creator videos. Write `query` "
             "as short English keywords (product + format + angle), e.g. 'serum honest review' or 'tent setup tutorial'. "
             "Use `filters` for hard constraints. Returns compact cards (id, creator, followers, region, product, format, hook, "
             "visible, cta, risk, ad_score 0-100, match 0-1). Every result is added to your working set; you can refer to it "
             "by id later. Issue several searches in parallel for different angles.",
             {"type": "object", "properties": {"query": {"type": "string"}, "filters": FILTERS_SCHEMA,
                                               "top_k": {"type": "integer", "minimum": 1, "maximum": 50}},
              "required": ["query"], "additionalProperties": False},
             search, timeout_s=config.tool_timeout_s),
        Tool("get_creative_detail", "Full details for up to 5 creatives: caption, transcript excerpt, keyframe descriptions, "
             "stats, ad-score breakdown, fast safety label, creator summary. Use only when cards are not enough to decide.",
             {"type": "object", "properties": {"ids": {"type": "array", "items": {"type": "string"}, "maxItems": 5}},
              "required": ["ids"], "additionalProperties": False}, detail, timeout_s=config.tool_timeout_s, cacheable=True),
        Tool("get_creator_profile", "Creator profiles for up to 8 handles: followers, tier, authenticity (0-1, low = likely "
             "inflated followers), brand_deals_90d, audience, median engagement, avg ad score.",
             {"type": "object", "properties": {"handles": {"type": "array", "items": {"type": "string"}, "maxItems": 8}},
              "required": ["handles"], "additionalProperties": False}, profile, timeout_s=config.tool_timeout_s),
        Tool("check_brand_safety", "Deep multimodal brand-safety check (caption + ASR + keyframes + on-screen text) for up to "
             "30 creatives. Catches issues the index's fast text-only label misses. Returns tier, issues and pass/fail under "
             "the risk tolerance.",
             {"type": "object", "properties": {"ids": {"type": "array", "items": {"type": "string"}, "maxItems": 30},
                                               "risk_tolerance": {"type": "string", "enum": ["strict", "moderate"]}},
              "required": ["ids"], "additionalProperties": False}, safety, timeout_s=config.tool_timeout_s),
        Tool("analyze_trends", "Aggregate what works in a category / market: formats, hooks and products ranked by average ad "
             "score and completion rate, plus top hashtags.",
             {"type": "object", "properties": {"category": {"type": "string", "enum": list(CATEGORIES)},
                                               "regions": {"type": "array", "items": {"type": "string", "enum": list(REGIONS)}}},
              "required": ["category"], "additionalProperties": False}, trends, timeout_s=config.tool_timeout_s, cacheable=True),
    ]
    if config.use_rerank:
        tools.append(Tool(
            "rerank_candidates", "Rerank candidates from the working set against the search brief: combines retrieval "
            "relevance, brief fit (product / format / visibility / CTA), ad value and advertiser preferences, then applies MMR "
            "so one creator or near-duplicate content does not dominate. Drops creatives that failed check_brand_safety. "
            "Omit `ids` to rerank the whole working set.",
            {"type": "object", "properties": {"ids": {"type": "array", "items": {"type": "string"}},
                                              "top_n": {"type": "integer", "minimum": 1, "maximum": 30},
                                              "criteria": {"type": "object", "description": "optional override of the brief"}},
             "additionalProperties": False}, rerank, timeout_s=config.tool_timeout_s))
    if config.use_skills and skills:
        tools.append(Tool("load_skill", "Load the full instructions of a skill listed in the system prompt.",
                          {"type": "object", "properties": {"name": {"type": "string", "enum": list(skills)}},
                           "required": ["name"], "additionalProperties": False}, load_skill, cacheable=False))
    tools.append(Tool(
        "submit_results", "Submit the final ordered shortlist (best first) and finish. Each item needs the id and a one-line "
        "reason grounded in the data (format, hook, visibility, ad score, creator vetting). `summary`: 1-3 sentences for the "
        "advertiser in their language.",
        {"type": "object", "properties": {
            "items": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "reason": {"type": "string"}},
                                                 "required": ["id", "reason"], "additionalProperties": False}},
            "summary": {"type": "string"}}, "required": ["items", "summary"], "additionalProperties": False},
        submit, terminal=True))
    return ToolRegistry(tools)


NEAR_DUP_COS = 0.90   # 迭代记录：0.75 时会惩罚 ~30% 本来就不同的同品同形式内容（其 cos p50=0.69/p99=0.88），见 docs/ITERATION_LOG.md


def _mmr(ids: list[str], scores: dict[str, float], store: CreativeStore, top_n: int, lam: float = 0.8) -> list[str]:
    """MMR：每步选 λ·相关性 − (1−λ)·与已选集合的最大冗余。冗余 = 同一达人(1.0) 或 内容近重复(相似度>阈值后线性增长)。"""
    sim = store.similarity_matrix(ids)
    handles = [store.by_id[i]["creator"]["handle"] for i in ids]
    remaining, selected = list(range(len(ids))), []
    while remaining and len(selected) < top_n:
        def val(r: int) -> float:
            red = 0.0
            for s in selected:
                red = max(red, 1.0 if handles[r] == handles[s] else max(0.0, (float(sim[r, s]) - NEAR_DUP_COS) / (1 - NEAR_DUP_COS)))
            return lam * scores[ids[r]] - (1 - lam) * red
        best = max(remaining, key=val)
        selected.append(best)
        remaining.remove(best)
    return [ids[i] for i in selected]
