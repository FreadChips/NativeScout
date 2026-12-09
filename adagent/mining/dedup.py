"""近重复（搬运/二次上传）检测：SimHash + 分段 LSH。

两两比较是 O(N²)，海量内容不可行。把 64 位指纹切成 4 段、每段 16 位：
若两指纹汉明距离 ≤ 3，由鸽巢原理至少有一段完全相同 → 只需在「任一段相同」的桶内比较。
这是 Google 网页去重论文里的经典做法，复杂度接近 O(N)。
"""
from __future__ import annotations

from collections import defaultdict

from adagent.text import hamming, simhash


def near_duplicate_groups(docs: dict[str, str], max_distance: int = 3, bands: int = 4) -> list[list[str]]:
    fp = {doc_id: simhash(text) for doc_id, text in docs.items()}
    width = 64 // bands
    buckets: dict[tuple[int, int], list[str]] = defaultdict(list)
    for doc_id, h in fp.items():
        for b in range(bands):
            buckets[(b, (h >> (b * width)) & ((1 << width) - 1))].append(doc_id)
    parent = {d: d for d in docs}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for ids in buckets.values():
        if len(ids) < 2:
            continue
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                if hamming(fp[ids[i]], fp[ids[j]]) <= max_distance:
                    parent[find(ids[i])] = find(ids[j])
    groups: dict[str, list[str]] = defaultdict(list)
    for d in docs:
        groups[find(d)].append(d)
    return [g for g in groups.values() if len(g) > 1]
