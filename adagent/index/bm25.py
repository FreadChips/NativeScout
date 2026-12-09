"""BM25 倒排索引（从零实现，便于理解稀疏检索的打分细节）。

score(q, d) = Σ_t IDF(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 - b + b·|d|/avgdl))
  * k1 控制词频饱和速度；b 控制文档长度归一化强度。
  * 优点：精确词匹配强、可解释、无需训练；缺点：不懂同义词/语义。→ 所以要和向量检索做混合。
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np


class BM25Index:
    def __init__(self, k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len: np.ndarray = np.zeros(0)
        self.avgdl = 0.0
        self.idf: dict[str, float] = {}
        self.n_docs = 0

    def build(self, docs: list[list[str]]) -> "BM25Index":
        self.n_docs = len(docs)
        self.doc_len = np.array([len(d) for d in docs], dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 0.0
        for i, toks in enumerate(docs):
            for term, tf in Counter(toks).items():
                self.postings[term].append((i, tf))
        for term, plist in self.postings.items():
            df = len(plist)
            self.idf[term] = math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))
        return self

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        """返回所有文档的分数向量（文档规模 ~1e3-1e5 时直接稠密累加即可；更大规模用 WAND/MaxScore 剪枝）。"""
        out = np.zeros(self.n_docs, dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / max(self.avgdl, 1e-6))
        for term in set(query_tokens):
            plist = self.postings.get(term)
            if not plist:
                continue
            idx = np.fromiter((p[0] for p in plist), dtype=np.int64, count=len(plist))
            tf = np.fromiter((p[1] for p in plist), dtype=np.float32, count=len(plist))
            out[idx] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm[idx])
        return out
