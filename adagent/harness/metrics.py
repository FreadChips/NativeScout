"""检索 / Agent 评测指标。

* Precision@k：返回的前 k 条里相关（grade≥1）的比例（分母固定为 k，少返回也算扣分）
* Recall@k：完全相关集合（grade=2）被找回的比例，分母 min(k, |R|)，保证满分可达
* nDCG@k：分级相关性 + 位置折损，衡量「排序」质量：DCG = Σ (2^g − 1) / log2(i + 2)
* Violation rate：返回结果中违反硬约束的比例 —— 广告场景里这是一票否决型指标（品牌安全事故的代价远大于少召回一条）
* Creator diversity：去重达人数 / 返回条数
"""
from __future__ import annotations

import math


def precision_at_k(ranked: list[str], grades: dict[str, int], k: int) -> float:
    return sum(1 for i in ranked[:k] if grades.get(i, 0) >= 1) / k if k else 0.0


def recall_at_k(ranked: list[str], grades: dict[str, int], k: int) -> float:
    rel = {i for i, g in grades.items() if g == 2}
    if not rel:
        return 1.0
    return len(rel & set(ranked[:k])) / min(k, len(rel))


def ndcg_at_k(ranked: list[str], grades: dict[str, int], k: int) -> float:
    dcg = sum((2 ** grades.get(i, 0) - 1) / math.log2(r + 2) for r, i in enumerate(ranked[:k]))
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(r + 2) for r, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def mrr(ranked: list[str], grades: dict[str, int]) -> float:
    for r, i in enumerate(ranked):
        if grades.get(i, 0) == 2:
            return 1.0 / (r + 1)
    return 0.0


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))]
