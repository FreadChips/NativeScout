"""投放价值打分（Ad-worthiness Score）。

可解释的加权打分卡：每个特征的贡献分都会存下来，前端展示「为什么这条素材值得投」。
  * 互动质量用「品类内百分位」而不是绝对值：美妆和户外的天然互动率不同，必须分组归一化；
  * 播放/粉丝比衡量破圈能力；完播率衡量内容抓人程度；
  * 创意要素：钩子强度、内容形式与转化的匹配度、产品露出、行动号召；
  * 达人真实度：低真实度（疑似刷量）的达人打折；已带 #ad 的商单内容扣分（不够「原生」）；
  * 时效衰减：半衰期约 3 个月。
真实系统中这里通常是一个用历史投放效果（CTR/CVR/ROAS）训练的模型，打分卡是冷启动或可解释的基线。
"""
from __future__ import annotations

import math
from bisect import bisect_left
from collections import defaultdict
from datetime import date

from adagent.taxonomy import FORMAT_CONVERSION_FIT, HOOK_STRENGTH

WEIGHTS = dict(engagement=22, reach=10, completion=16, hook=12, format_fit=12, visibility=10, cta=6, authenticity=8, recency=4)
TODAY = date(2026, 12, 6)


def engagement_rate(stats: dict) -> float:
    v = max(stats["views"], 1)
    return (stats["likes"] + 2 * stats["comments"] + 3 * stats["shares"] + 2 * stats["saves"]) / v


class AdScorer:
    def fit(self, items: list[dict]) -> "AdScorer":
        """items: [{category, stats, followers}]，按品类建立互动率 / 播放粉丝比的经验分布。"""
        self.er: dict[str, list[float]] = defaultdict(list)
        self.reach: dict[str, list[float]] = defaultdict(list)
        for it in items:
            self.er[it["category"]].append(engagement_rate(it["stats"]))
            self.reach[it["category"]].append(it["stats"]["views"] / max(it["followers"], 1))
        for d in (self.er, self.reach):
            for k in d:
                d[k].sort()
        return self

    @staticmethod
    def _pct(sorted_vals: list[float], x: float) -> float:
        return bisect_left(sorted_vals, x) / max(len(sorted_vals), 1) if sorted_vals else 0.5

    def score(self, *, category: str, stats: dict, followers: int, tags: dict, authenticity: float, posted_at: str) -> tuple[float, dict]:
        days = (TODAY - date.fromisoformat(posted_at)).days
        feats = dict(
            engagement=self._pct(self.er.get(category, []), engagement_rate(stats)),
            reach=self._pct(self.reach.get(category, []), stats["views"] / max(followers, 1)),
            completion=min(1.0, stats["completion_rate"] / 0.7),
            hook=HOOK_STRENGTH.get(tags.get("hook") or None, 0.3),
            format_fit=FORMAT_CONVERSION_FIT.get(tags.get("format") or None, 0.4),
            visibility=1.0 if tags.get("product_visible") else 0.0,
            cta=1.0 if tags.get("has_cta") else 0.4,   # 没有 CTA 也能投：投放时可以在广告组件里补
            authenticity=authenticity,
            recency=math.exp(-max(days, 0) / 130),
        )
        breakdown = {k: round(WEIGHTS[k] * v, 1) for k, v in feats.items()}
        penalty = 3.0 if tags.get("sponsored") else 0.0
        if penalty:
            breakdown["sponsored_penalty"] = -penalty
        return round(max(0.0, sum(WEIGHTS[k] * v for k, v in feats.items()) - penalty), 1), breakdown
