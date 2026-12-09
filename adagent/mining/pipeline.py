"""原生内容挖掘链路：海量原始内容 → 可投放的创意素材库。

  raw posts ─▶ ① 预过滤 ─▶ ② 近重复去重 ─▶ ③ 感知(多模态文档) ─▶ ④ 标签抽取 ─▶ ⑤ 品牌安全快检
            ─▶ ⑥ 投放价值打分 ─▶ ⑦ 价值门槛 ─▶ creative library（+ 索引文本 / 文档扩展）

设计原则 —— 漏斗 + 级联（cascade）：越便宜的步骤越靠前、处理越多的数据；越贵的步骤（LLM/多模态）越靠后、
只处理幸存者。每个阶段都记录输入/输出/耗时，最后对照合成数据的真值评估抽取准确率。

运行：python -m adagent.mining.pipeline [--extractor rules|llm] [--llm-sample 50]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

from adagent.config import DATA_DIR
from adagent.mining.dedup import near_duplicate_groups
from adagent.mining.extract import LLMExtractor, RuleExtractor
from adagent.mining.perception import PrecomputedPerception
from adagent.mining.safety import deep_check, fast_check
from adagent.mining.scoring import AdScorer
from adagent.taxonomy import FORMATS, PRODUCTS, follower_tier

MIN_DURATION, MIN_VIEWS, MIN_AD_SCORE = 6, 500, 35.0


def _prf(pred: list[bool], gold: list[bool]) -> dict:
    tp = sum(p and g for p, g in zip(pred, gold))
    fp = sum(p and not g for p, g in zip(pred, gold))
    fn = sum(g and not p for p, g in zip(pred, gold))
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    return {"precision": round(prec, 3), "recall": round(rec, 3),
            "f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0, "support": sum(gold)}


def tag_accuracy(preds: dict[str, dict], truth: dict[str, dict]) -> dict:
    ids = list(preds)
    out = {}
    for f in ("product", "format", "hook"):
        out[f] = {"accuracy": round(sum((preds[i].get(f) or None) == (truth[i][f] or None) for i in ids) / max(len(ids), 1), 3)}
    for f in ("product_visible", "has_cta", "sponsored"):
        out[f] = _prf([bool(preds[i].get(f)) for i in ids], [bool(truth[i][f]) for i in ids])
    return out


def index_text(post: dict, tags: dict, creator: dict) -> str:
    """文档扩展（document expansion）：把抽取出的规范化标签及其同义词写进索引文本，
    让「serum unboxing」这样的查询词能命中原文没出现过的同义表达。"""
    parts = [post["caption"], post["transcript"], " ".join(post["frames"])]
    if tags.get("product"):
        P = PRODUCTS[tags["product"]]
        parts.append(f"product: {P['name']} {' '.join(P['en'])} {P['benefit']}")
    if tags.get("format"):
        parts.append(f"format: {tags['format'].replace('_', ' ')} {' '.join(FORMATS[tags['format']]['search_terms'])}")
    parts.append(f"category: {tags.get('category', '')} niche: {creator['niche']}")
    return "\n".join(parts)


async def run(extractor: str = "rules", llm_sample: int = 0, llm_mode: str = "auto", verbose: bool = True) -> dict:
    t_all = time.perf_counter()
    raw_dir = DATA_DIR / "raw"
    creators = {c["creator_id"]: c for c in json.loads((raw_dir / "creators.json").read_text(encoding="utf-8"))}
    posts = [json.loads(line) for line in (raw_dir / "posts.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    truth = {p["post_id"]: p.pop("_truth") for p in posts}   # 真值只用于评估，链路本身看不到
    stages: list[dict] = []

    def stage(name: str, n_in: int, n_out: int, t0: float, **notes) -> None:
        stages.append(dict(name=name, input=n_in, output=n_out, dropped=n_in - n_out,
                           ms=round((time.perf_counter() - t0) * 1000, 1), **notes))

    # ① 预过滤：过短 / 播放过低（规则，成本≈0）
    t0 = time.perf_counter()
    kept = [p for p in posts if p["duration_sec"] >= MIN_DURATION and p["stats"]["views"] >= MIN_VIEWS]
    stage("prefilter", len(posts), len(kept), t0, rule=f"duration>={MIN_DURATION}s & views>={MIN_VIEWS}")

    # ② 近重复去重：SimHash + LSH，组内保留播放最高的（大概率是原作者）
    t0 = time.perf_counter()
    groups = near_duplicate_groups({p["post_id"]: p["transcript"] + " " + " ".join(p["frames"]) for p in kept})
    by_id = {p["post_id"]: p for p in kept}
    dropped_dups, group_size = set(), {}
    for g in groups:
        g_sorted = sorted(g, key=lambda i: -by_id[i]["stats"]["views"])
        dropped_dups.update(g_sorted[1:])
        group_size[g_sorted[0]] = len(g)
    n_in = len(kept)
    kept = [p for p in kept if p["post_id"] not in dropped_dups]
    stage("dedup", n_in, len(kept), t0, groups=len(groups), method="simhash64 + 4-band LSH, hamming<=3")

    # ③ 感知：多模态文档（本 demo 为预计算结果）
    t0 = time.perf_counter()
    perception = PrecomputedPerception()
    kept = [perception.perceive(p) for p in kept]
    stage("perception", len(kept), len(kept), t0, impl=perception.name)

    # ④ 标签抽取
    t0 = time.perf_counter()
    rules = RuleExtractor()
    preds = {p["post_id"]: rules.extract(p) for p in kept}
    llm_compare = None
    if extractor == "llm" or llm_sample:
        from adagent.llm import get_llm
        llm = get_llm(llm_mode)
        lx = LLMExtractor(llm, cache_path=DATA_DIR / "cache" / f"extract_{llm.name}.json")
        sample = kept if extractor == "llm" and not llm_sample else random.Random(7).sample(kept, min(llm_sample, len(kept)))
        llm_preds = dict(zip([p["post_id"] for p in sample], await asyncio.gather(*(lx.extract(p) for p in sample))))
        lx.save()
        sample_truth = {i: truth[i] for i in llm_preds}
        llm_compare = {"provider": llm.name, "model": llm.model, "n": len(llm_preds), "llm_calls": lx.calls,
                       "rules": tag_accuracy({i: preds[i] for i in llm_preds}, sample_truth),
                       "llm": tag_accuracy(llm_preds, sample_truth)}
        if extractor == "llm":
            preds.update(llm_preds)
    for p in kept:
        preds[p["post_id"]]["category"] = PRODUCTS[preds[p["post_id"]]["product"]]["category"] if preds[p["post_id"]]["product"] else ""
    stage("extraction", len(kept), len(kept), t0, impl=extractor, llm_sample=llm_sample)

    # ⑤ 品牌安全快检：只看文本；高风险直接拦截不入库，中风险入库但打标（由检索侧按客户容忍度过滤）
    t0 = time.perf_counter()
    safety = {p["post_id"]: fast_check(p["caption"], p["transcript"]) for p in kept}
    n_in = len(kept)
    kept = [p for p in kept if safety[p["post_id"]]["tier"] != "high"]
    stage("brand_safety_fast", n_in, len(kept), t0, blocked_high=n_in - len(kept),
          flagged_medium=sum(1 for p in kept if safety[p["post_id"]]["tier"] == "medium"))

    # ⑥ 打分
    t0 = time.perf_counter()
    scorer = AdScorer().fit([{"category": preds[p["post_id"]]["category"], "stats": p["stats"],
                              "followers": creators[p["creator_id"]]["followers"]} for p in kept])
    scores = {}
    for p in kept:
        c = creators[p["creator_id"]]
        scores[p["post_id"]] = scorer.score(category=preds[p["post_id"]]["category"], stats=p["stats"], followers=c["followers"],
                                            tags=preds[p["post_id"]], authenticity=c["authenticity"], posted_at=p["posted_at"])
    stage("ad_scoring", len(kept), len(kept), t0)

    # ⑦ 价值门槛
    t0 = time.perf_counter()
    n_in = len(kept)
    kept = [p for p in kept if scores[p["post_id"]][0] >= MIN_AD_SCORE and preds[p["post_id"]]["product"]]
    stage("value_gate", n_in, len(kept), t0, rule=f"ad_score>={MIN_AD_SCORE} & product recognized")

    # 写出素材库
    library = []
    for p in kept:
        c = creators[p["creator_id"]]
        tags = preds[p["post_id"]]
        library.append(dict(
            id=p["post_id"],
            creator=dict(creator_id=c["creator_id"], handle=c["handle"], followers=c["followers"], region=c["region"], niche=c["niche"],
                         authenticity=c["authenticity"], verified=c["verified"], tier=follower_tier(c["followers"]),
                         audience=c["audience"], brand_deals_90d=c["brand_deals_90d"]),
            caption=p["caption"], hashtags=p["hashtags"], transcript=p["transcript"], frames=p["frames"], audio=p["audio"],
            duration_sec=p["duration_sec"], lang=p["lang"], posted_at=p["posted_at"], stats=p["stats"],
            tags=tags, safety=safety[p["post_id"]], ad_score=scores[p["post_id"]][0], score_breakdown=scores[p["post_id"]][1],
            dup_group_size=group_size.get(p["post_id"], 1), index_text=index_text(p, tags, c),
        ))
    library.sort(key=lambda x: x["id"])
    with (DATA_DIR / "creatives.jsonl").open("w", encoding="utf-8") as f:
        for item in library:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    # 只读真值的评估集（labels 用），单独存放
    (DATA_DIR / "eval" / "truth.json").write_text(json.dumps(truth), encoding="utf-8")

    # ---------------- 评估（对照真值）
    reached_extraction = {p["post_id"] for p in posts if p["duration_sec"] >= MIN_DURATION and p["stats"]["views"] >= MIN_VIEWS
                          and p["post_id"] not in dropped_dups}
    all_after_dedup = [p for p in posts if p["post_id"] in reached_extraction]
    fast = [fast_check(p["caption"], p["transcript"])["tier"] != "none" for p in all_after_dedup]
    deep = [deep_check(p["caption"], p["transcript"], p["frames"])["tier"] != "none" for p in all_after_dedup]
    gold = [truth[p["post_id"]]["safety"] is not None for p in all_after_dedup]
    prefiltered = [p for p in posts if p["duration_sec"] >= MIN_DURATION and p["stats"]["views"] >= MIN_VIEWS]
    report = dict(
        generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        totals=dict(raw_posts=len(posts), creators=len(creators), library=len(library),
                    total_ms=round((time.perf_counter() - t_all) * 1000, 1)),
        stages=stages,
        extraction_accuracy=tag_accuracy({i: preds[i] for i in reached_extraction}, {i: truth[i] for i in reached_extraction}),
        llm_vs_rules=llm_compare,
        safety_eval=dict(fast_text_only=_prf(fast, gold), deep_multimodal=_prf(deep, gold)),
        dedup_eval=_prf([p["post_id"] in dropped_dups for p in prefiltered], [truth[p["post_id"]]["dup_of"] is not None for p in prefiltered]),
        distributions=dict(
            category=Counter(x["tags"]["category"] for x in library), format=Counter(x["tags"]["format"] for x in library),
            hook=Counter(x["tags"]["hook"] or "unknown" for x in library), region=Counter(x["creator"]["region"] for x in library),
            safety_tier=Counter(x["safety"]["tier"] for x in library), tier=Counter(x["creator"]["tier"] for x in library),
            ad_score_hist=Counter(int(x["ad_score"] // 10 * 10) for x in library),
        ),
    )
    (DATA_DIR / "mining_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    if verbose:
        print(f"{'stage':<20}{'in':>6}{'out':>6}{'ms':>9}")
        for s in stages:
            print(f"{s['name']:<20}{s['input']:>6}{s['output']:>6}{s['ms']:>9}")
        ea = report["extraction_accuracy"]
        print("extraction:", {k: v.get("accuracy", v.get("f1")) for k, v in ea.items()})
        print("safety fast/deep recall:", report["safety_eval"]["fast_text_only"]["recall"], report["safety_eval"]["deep_multimodal"]["recall"])
        print("dedup:", report["dedup_eval"])
        print(f"library={len(library)} written to {DATA_DIR / 'creatives.jsonl'}")
    return report


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="NativeScout 内容挖掘链路")
    ap.add_argument("--extractor", choices=["rules", "llm"], default="rules")
    ap.add_argument("--llm-sample", type=int, default=0, help="抽样 N 条用 LLM 抽取，并与规则对比准确率")
    ap.add_argument("--llm", default="auto", choices=["auto", "mock", "anthropic"])
    args = ap.parse_args()
    asyncio.run(run(args.extractor, args.llm_sample, args.llm))


if __name__ == "__main__":
    main()
