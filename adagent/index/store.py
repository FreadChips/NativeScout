"""创意素材库：元数据过滤 + 混合检索（BM25 ⊕ 向量，RRF 融合）。

检索流程（"pre-filter + hybrid retrieval"）：
  1. 结构化过滤：品类/产品/地区/粉丝量/风险等级等先变成布尔 mask（向量化，O(N)）
  2. 稀疏检索 BM25 + 稠密检索 cosine，各取 Top-N
  3. RRF（Reciprocal Rank Fusion）融合：score = Σ 1/(k + rank_i)
     —— 只用名次不用分值，天然规避两路分数量纲不一致的问题，工业界很常用。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from adagent.index.bm25 import BM25Index
from adagent.index.embedding import HashingEmbedder
from adagent.taxonomy import RISK_ORDER
from adagent.text import tokenize


@dataclass
class SearchFilters:
    category: str | None = None
    product: str | None = None
    formats: list[str] | None = None
    regions: list[str] | None = None
    min_followers: int | None = None
    max_followers: int | None = None
    product_visible: bool | None = None
    has_cta: bool | None = None
    max_risk: str | None = "low"          # 默认只要 none/low 风险的内容
    exclude_sponsored: bool = False
    exclude_ids: list[str] = field(default_factory=list)
    exclude_creators: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict | None) -> "SearchFilters":
        d = d or {}
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__ and v is not None}
        return cls(**known)

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v not in (None, [], False)}


@dataclass
class Hit:
    id: str
    score: float
    bm25_rank: int | None
    vec_rank: int | None
    bm25: float
    cosine: float


class CreativeStore:
    def __init__(self, creatives: list[dict], rrf_k: int = 60):
        self.items = creatives
        self.by_id = {c["id"]: c for c in creatives}
        self.pos = {c["id"]: i for i, c in enumerate(creatives)}
        self.rrf_k = rrf_k
        texts = [c["index_text"] for c in creatives]
        self.bm25 = BM25Index().build([tokenize(t) for t in texts])
        self.embedder = HashingEmbedder().fit(texts)
        self.vectors = self.embedder.encode(texts)
        # 列式元数据，过滤时全部向量化
        g = lambda f: np.array([f(c) for c in creatives])  # noqa: E731
        self._cat = g(lambda c: c["tags"]["category"] or "")
        self._prod = g(lambda c: c["tags"]["product"] or "")
        self._fmt = g(lambda c: c["tags"]["format"] or "")
        self._region = g(lambda c: c["creator"]["region"])
        self._followers = g(lambda c: c["creator"]["followers"]).astype(np.int64)
        self._visible = g(lambda c: bool(c["tags"]["product_visible"]))
        self._cta = g(lambda c: bool(c["tags"]["has_cta"]))
        self._risk = g(lambda c: RISK_ORDER[c["safety"]["tier"]])
        self._sponsored = g(lambda c: bool(c["tags"]["sponsored"]))
        self._handle = g(lambda c: c["creator"]["handle"])

    @classmethod
    def load(cls, path: str | Path) -> "CreativeStore":
        with open(path, encoding="utf-8") as f:
            return cls([json.loads(line) for line in f if line.strip()])

    def __len__(self) -> int:
        return len(self.items)

    # ------------------------------------------------------------------ filtering
    def mask(self, f: SearchFilters) -> np.ndarray:
        m = np.ones(len(self.items), dtype=bool)
        if f.category:
            m &= self._cat == f.category
        if f.product:
            m &= self._prod == f.product
        if f.formats:
            m &= np.isin(self._fmt, f.formats)
        if f.regions:
            m &= np.isin(self._region, f.regions)
        if f.min_followers is not None:
            m &= self._followers >= int(f.min_followers)
        if f.max_followers is not None:
            m &= self._followers <= int(f.max_followers)
        if f.product_visible is not None:
            m &= self._visible == bool(f.product_visible)
        if f.has_cta is not None:
            m &= self._cta == bool(f.has_cta)
        if f.max_risk:
            m &= self._risk <= RISK_ORDER.get(f.max_risk, 1)
        if f.exclude_sponsored:
            m &= ~self._sponsored
        if f.exclude_ids:
            m &= ~np.isin(np.array([c["id"] for c in self.items]), f.exclude_ids)
        if f.exclude_creators:
            m &= ~np.isin(self._handle, f.exclude_creators)
        return m

    # ------------------------------------------------------------------ retrieval
    def search(self, query: str, filters: SearchFilters | None = None, top_k: int = 20,
               mode: str = "hybrid", candidate_n: int = 200) -> tuple[list[Hit], int]:
        """返回 (hits, 过滤后候选总数)。mode ∈ {hybrid, bm25, vector}。"""
        filters = filters or SearchFilters()
        m = self.mask(filters)
        n_matched = int(m.sum())
        if n_matched == 0:
            return [], 0
        bm = self.bm25.scores(tokenize(query)) if mode in ("hybrid", "bm25") else np.zeros(len(self.items))
        cos = (self.vectors @ self.embedder.encode([query])[0]) if mode in ("hybrid", "vector") else np.zeros(len(self.items))

        def ranked(scores: np.ndarray, require_positive: bool) -> list[int]:
            s = np.where(m, scores, -np.inf)
            if require_positive:
                s = np.where(s > 0, s, -np.inf)
            k = min(candidate_n, int(np.isfinite(s).sum()))
            if k == 0:
                return []
            idx = np.argpartition(-s, k - 1)[:k]
            return idx[np.argsort(-s[idx])].tolist()

        bm_list = ranked(bm, True) if mode in ("hybrid", "bm25") else []
        vec_list = ranked(cos, False) if mode in ("hybrid", "vector") else []
        bm_rank = {i: r for r, i in enumerate(bm_list)}
        vec_rank = {i: r for r, i in enumerate(vec_list)}
        fused: dict[int, float] = {}
        for i in set(bm_list) | set(vec_list):
            s = 0.0
            if i in bm_rank:
                s += 1.0 / (self.rrf_k + bm_rank[i] + 1)
            if i in vec_rank:
                s += 1.0 / (self.rrf_k + vec_rank[i] + 1)
            fused[i] = s
        top = sorted(fused, key=lambda i: -fused[i])[:top_k]
        hits = [Hit(id=self.items[i]["id"], score=round(fused[i], 5),
                    bm25_rank=(bm_rank[i] + 1) if i in bm_rank else None,
                    vec_rank=(vec_rank[i] + 1) if i in vec_rank else None,
                    bm25=round(float(bm[i]), 3), cosine=round(float(cos[i]), 3)) for i in top]
        return hits, n_matched

    def similarity_matrix(self, ids: list[str]) -> np.ndarray:
        v = self.vectors[[self.pos[i] for i in ids]]
        return v @ v.T

    def segment(self, category: str | None = None, regions: list[str] | None = None) -> list[dict]:
        m = self.mask(SearchFilters(category=category, regions=regions, max_risk="low"))
        return [self.items[i] for i in np.flatnonzero(m)]
