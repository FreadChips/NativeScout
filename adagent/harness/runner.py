"""评测 Harness：在同一评测集上批量运行多个 Harness 变体，产出可对比的指标报告（消融实验）。

    python -m adagent.harness.runner                         # 默认跑全部变体（Mock LLM，完全可复现）
    python -m adagent.harness.runner --variants full,no_critic --llm anthropic --judge

产出：reports/eval_<时间>.json（逐查询明细）、reports/latest.json（前端评测看板读取）、reports/latest.md
数据驱动迭代的闭环：改 prompt / 工具 / 节点 → 跑评测 → 看哪个指标动了、哪些 case 变好变坏 → 再改。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from adagent.agent.orchestrator import Orchestrator
from adagent.config import DATA_DIR, REPORTS_DIR, VARIANTS, variant
from adagent.harness.labels import Labeler, load_queries
from adagent.harness.metrics import mrr, ndcg_at_k, percentile, precision_at_k, recall_at_k
from adagent.index.store import CreativeStore
from adagent.llm import get_llm

METRIC_KEYS = ["precision@k", "recall@k", "ndcg@k", "mrr", "value@k", "violation_rate", "creator_diversity", "success"]


async def eval_variant(name: str, store: CreativeStore, labeler: Labeler, queries, llm, concurrency: int = 4,
                       use_judge: bool = False) -> dict:
    orch = Orchestrator(store, llm, variant(name))
    sem = asyncio.Semaphore(concurrency)

    async def one(q):
        async with sem:
            r = await orch.run(q.query)
        rec = {"id": q.id, "query": q.query, "status": r["status"], "stats": r["stats"], "warnings": r["warnings"],
               "returned": [i["id"] for i in r["items"]], "brief": r["brief"], "critic_rounds": r["stats"]["critic_rounds"]}
        if q.expect_clarification:
            rec["clarify_correct"] = r["status"] == "clarify"
            return rec
        rec["clarify_correct"] = r["status"] != "clarify"
        crit = q.criteria
        grades = labeler.grades(crit)
        k = 8
        ranked = rec["returned"]
        viol = {i: labeler.violations_of(i, crit) for i in ranked}
        n_viol = sum(1 for v in viol.values() if v)
        handles = [store.by_id[i]["creator"]["handle"] for i in ranked if i in store.by_id]
        rec["metrics"] = {
            "precision@k": precision_at_k(ranked, grades, k), "recall@k": recall_at_k(ranked, grades, k),
            "ndcg@k": ndcg_at_k(ranked, grades, k), "mrr": mrr(ranked, grades),
            "violation_rate": n_viol / len(ranked) if ranked else 0.0,
            "creator_diversity": len(set(handles)) / len(handles) if handles else 0.0,
            # 业务价值：返回内容的「真实创意质量」均值（真值隐变量，驱动互动/完播），衡量是否把高价值素材排上来。
            # 只看相关性会系统性低估精排的价值——精排本来就在用一点相关性换投放价值。
            "value@k": (sum(labeler.truth[i]["quality"] for i in ranked[:k]) / len(ranked[:k])) if ranked else 0.0,
        }
        rec["metrics"]["success"] = float(rec["metrics"]["recall@k"] >= 0.5 and n_viol == 0)
        rec["grades"] = [grades.get(i, 0) for i in ranked]
        rec["violations"] = {i: v for i, v in viol.items() if v}
        rec["relevant_available"] = sum(1 for g in grades.values() if g == 2)
        if use_judge and llm.name != "mock" and r["items"]:
            from adagent.harness.judge import judge
            rec["judge"] = await judge(llm, q.query, r["items"], r["summary"])
        return rec

    t0 = time.perf_counter()
    per_query = await asyncio.gather(*(one(q) for q in queries))
    wall = time.perf_counter() - t0
    scored = [r for r in per_query if "metrics" in r]
    summary = {m: round(statistics.mean(r["metrics"][m] for r in scored), 4) for m in METRIC_KEYS}
    lat = [r["stats"]["latency_ms"] for r in per_query]
    usage = [r["stats"]["usage"] for r in per_query]
    summary.update({
        "clarify_accuracy": round(statistics.mean(float(r["clarify_correct"]) for r in per_query), 4),
        "avg_llm_calls": round(statistics.mean(r["stats"]["llm_calls"] for r in per_query), 2),
        "avg_tool_calls": round(statistics.mean(r["stats"]["tool_calls"] for r in per_query), 2),
        "avg_react_steps": round(statistics.mean(r["stats"]["react_steps"] for r in per_query), 2),
        "avg_critic_rounds": round(statistics.mean(r["stats"]["critic_rounds"] for r in per_query), 2),
        "avg_input_tokens": round(statistics.mean(u["input_tokens"] for u in usage)),
        "avg_output_tokens": round(statistics.mean(u["output_tokens"] for u in usage)),
        "tokens_estimated": any(u["estimated"] for u in usage),
        "latency_p50_ms": round(percentile(lat, 0.5), 1), "latency_p95_ms": round(percentile(lat, 0.95), 1),
        "errors": sum(1 for r in per_query if r["status"] == "error"), "wall_s": round(wall, 2),
        "violation_types": dict(Counter(v.split(":")[0] if not v.startswith("unsafe") else v for r in scored
                                        for vs in r.get("violations", {}).values() for v in vs)),
    })
    if use_judge and any("judge" in r for r in per_query):
        js = [r["judge"] for r in per_query if r.get("judge")]
        summary["judge"] = {k: round(statistics.mean(j[k] for j in js), 2) for k in ("relevance", "constraint_adherence", "explanation_quality")}
    return {"variant": name, "config": variant(name).to_dict(), "summary": summary, "per_query": per_query}


def to_markdown(report: dict) -> str:
    rows = report["variants"]
    lines = [f"# 评测报告 · {report['generated_at']}", "",
             f"LLM: `{report['llm']['provider']}/{report['llm']['model']}` · 查询数 {report['n_queries']}"
             f"（其中澄清类 {report['n_clarify']}）· 素材库 {report['library_size']} 条", "",
             "| 变体 | P@8 | R@8 | nDCG@8 | Value@8 | 违规率 | 达人多样性 | 成功率 | 澄清准确率 | LLM 调用 | 工具调用 | 评审轮次 | P50 延迟 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in rows:
        s = v["summary"]
        lines.append(f"| {v['variant']} | {s['precision@k']:.3f} | {s['recall@k']:.3f} | {s['ndcg@k']:.3f} | {s['value@k']:.3f} | {s['violation_rate']:.3f} | "
                     f"{s['creator_diversity']:.3f} | {s['success']:.3f} | {s['clarify_accuracy']:.3f} | {s['avg_llm_calls']} | "
                     f"{s['avg_tool_calls']} | {s['avg_critic_rounds']} | {s['latency_p50_ms']}ms |")
    lines += ["", "> Mock 模式下 token 为估算值；延迟为本地实测（不含真实 LLM 网络耗时）。", ""]
    base = next((v for v in rows if v["variant"] == "full"), rows[0])
    lines += ["## 逐查询对比（nDCG@8）", "", "| 查询 | " + " | ".join(v["variant"] for v in rows) + " |",
              "|---|" + "---|" * len(rows)]
    for i, q in enumerate(base["per_query"]):
        cells = []
        for v in rows:
            r = v["per_query"][i]
            cells.append("澄清✓" if r.get("clarify_correct") and "metrics" not in r else
                         ("澄清✗" if "metrics" not in r else f"{r['metrics']['ndcg@k']:.2f}" + (" ⚠" if r.get("violations") else "")))
        lines.append(f"| {q['id']} {q['query'][:28]} | " + " | ".join(cells) + " |")
    lines += ["", "⚠ = 结果中含硬约束违规条目。"]
    return "\n".join(lines)


async def main_async(args) -> dict:
    store = CreativeStore.load(DATA_DIR / "creatives.jsonl")
    truth = json.loads((DATA_DIR / "eval" / "truth.json").read_text(encoding="utf-8"))
    labeler = Labeler(store.items, truth)
    queries = load_queries(DATA_DIR / "eval" / "queries.jsonl")
    if args.limit:
        queries = queries[: args.limit]
    llm = get_llm(args.llm)
    names = list(VARIANTS) if args.variants == "all" else [v.strip() for v in args.variants.split(",")]
    results = []
    for name in names:
        r = await eval_variant(name, store, labeler, queries, llm, args.concurrency, args.judge)
        s = r["summary"]
        print(f"{name:<14} P@8={s['precision@k']:.3f} R@8={s['recall@k']:.3f} nDCG@8={s['ndcg@k']:.3f} value={s['value@k']:.3f} "
              f"viol={s['violation_rate']:.3f} succ={s['success']:.3f} clarify={s['clarify_accuracy']:.2f} "
              f"llm={s['avg_llm_calls']} tools={s['avg_tool_calls']} p50={s['latency_p50_ms']}ms")
        results.append(r)
    report = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "llm": {"provider": llm.name, "model": llm.model},
              "n_queries": len(queries), "n_clarify": sum(q.expect_clarification for q in queries),
              "library_size": len(store), "variants": results}
    REPORTS_DIR.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for path in (REPORTS_DIR / f"eval_{stamp}.json", REPORTS_DIR / "latest.json"):
        path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (REPORTS_DIR / "latest.md").write_text(to_markdown(report), encoding="utf-8")
    print(f"report -> {REPORTS_DIR / 'latest.md'}")
    return report


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="NativeScout 评测 Harness")
    ap.add_argument("--variants", default="all", help=f"逗号分隔，可选：{','.join(VARIANTS)}，或 all")
    ap.add_argument("--llm", default="mock", choices=["mock", "anthropic", "auto"])
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--judge", action="store_true", help="额外用 LLM-as-judge 打分（仅真实 LLM）")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
