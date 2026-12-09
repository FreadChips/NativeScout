"""评审节点（Critic / Reflection）：代码硬校验 + LLM 软评审。

分工原则 —— 能用代码判定的绝不交给模型：
  * 硬约束（地区、粉丝区间、深度品牌安全、近重复、同一达人过多）由代码校验，确定、可审计、零幻觉；
  * 软相关性（这条内容到底贴不贴合需求）交给 LLM 打分。
不通过时生成结构化反馈，追加到搜索 Agent 的对话里让它修正（append-only），最多打回 max_critic_rounds 次；
仍不通过则由 Harness 兜底剔除违规项（last line of defense）。
"""
from __future__ import annotations

import json
from collections import Counter

from adagent.index.store import CreativeStore
from adagent.mining.safety import deep_check
from adagent.taxonomy import RELATED_FORMATS
from adagent.text import hamming, simhash


def hard_checks(brief: dict, ids: list[str], store: CreativeStore) -> dict:
    violations: dict[str, list[str]] = {}

    def flag(cid: str, msg: str) -> None:
        violations.setdefault(cid, []).append(msg)

    tol = brief.get("risk_tolerance", "strict")
    per_creator: Counter = Counter()
    fps: list[tuple[str, int]] = []
    for cid in ids:
        it = store.by_id[cid]
        c = it["creator"]
        r = deep_check(it["caption"], it["transcript"], it["frames"])
        bad = [i for i in r["issues"] if not (tol == "moderate" and i in ("alcohol", "engagement_bait")) and i != "engagement_bait"]
        if bad:
            flag(cid, f"brand safety: {', '.join(bad)} (deep multimodal check)")
        if brief.get("regions") and c["region"] not in brief["regions"]:
            flag(cid, f"market {c['region']} not in {brief['regions']}")
        if brief.get("min_followers") and c["followers"] < brief["min_followers"]:
            flag(cid, f"followers {c['followers']} < {brief['min_followers']}")
        if brief.get("max_followers") and c["followers"] > brief["max_followers"]:
            flag(cid, f"followers {c['followers']} > {brief['max_followers']}")
        per_creator[c["handle"]] += 1
        if per_creator[c["handle"]] > 2:
            flag(cid, f"more than 2 creatives from {c['handle']}")
        fp = simhash(it["transcript"] + " " + " ".join(it["frames"]))
        for other, ofp in fps:
            if hamming(fp, ofp) <= 6:
                flag(cid, f"near-duplicate of {other}")
                break
        fps.append((cid, fp))
    return {"violations": violations}


def rule_review(brief: dict, cards: list[dict]) -> dict:
    """软评审的规则版本（Mock 模式 / LLM 失败时的降级）。"""
    want_p, want_f = brief.get("product"), brief.get("formats") or []
    related = {r for f in want_f for r in RELATED_FORMATS.get(f, [])}
    scores = []
    for c in cards:
        if want_p and c["product"] != want_p:
            scores.append({"id": c["id"], "score": 0, "reason": f"product is {c['product']}, brief wants {want_p}"})
        elif want_f and c["format"] not in want_f:
            scores.append({"id": c["id"], "score": 1, "reason": f"format {c['format']} not requested"
                           + (" (related)" if c["format"] in related else "")})
        elif brief.get("product_visible") and not c["visible"]:
            scores.append({"id": c["id"], "score": 1, "reason": "product not clearly visible"})
        else:
            scores.append({"id": c["id"], "score": 2, "reason": "fits brief"})
    zeros = [s for s in scores if s["score"] == 0]
    return {"verdict": "revise" if zeros else "pass", "item_scores": scores,
            "feedback": ("Replace off-brief items: " + "; ".join(f"{s['id']} ({s['reason']})" for s in zeros)) if zeros else "Looks good."}


def build_feedback(rejected: dict[str, list[str]], weak: list[str], shortfall: int) -> str:
    payload = {"rejected_ids": list(rejected), "reasons": rejected, "weak_ids": weak, "missing_items": shortfall}
    return ("<reviewer_feedback>" + json.dumps(payload, ensure_ascii=False) + "</reviewer_feedback>\n"
            "Replace every rejected id with an eligible candidate (working set or a new search that respects all hard "
            "constraints), keep the good ones, then call submit_results again.")
