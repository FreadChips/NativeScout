"""向量化（Embedding）。

默认用「特征哈希」离线向量：词 unigram + bigram + 字符 3-gram → 哈希到固定维度 → TF-IDF 加权 → L2 归一化。
  * 零依赖、确定性、毫秒级，能提供一定的模糊匹配能力（sneaker≈sneakers、tutorial≈tutorials）。
  * 它不是语义模型：真实系统会换成多模态 Embedding（如 CLIP 类图文双塔、或视频 Embedding 模型），
    把关键帧图像和文本映射到同一空间，再用 ANN 索引（HNSW / IVF-PQ，Milvus/Faiss）检索。
接口 `Embedder.encode(texts) -> np.ndarray[N, D]` 保持不变，替换实现即可。
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from adagent.text import stable_hash, tokenize


class Embedder(Protocol):
    dim: int

    def fit(self, texts: list[str]) -> "Embedder": ...

    def encode(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.idf = np.ones(dim, dtype=np.float32)

    def _features(self, text: str) -> dict[int, float]:
        toks = tokenize(text)
        feats: dict[int, float] = {}

        def add(key: str, w: float) -> None:
            h = stable_hash(key)
            idx = h % self.dim
            sign = 1.0 if (h >> 31) & 1 else -1.0   # 符号哈希，降低碰撞带来的系统性偏差
            feats[idx] = feats.get(idx, 0.0) + sign * w

        for i, t in enumerate(toks):
            add("w:" + t, 1.0)
            if i + 1 < len(toks):
                add("b:" + t + "_" + toks[i + 1], 0.7)
            padded = f"#{t}#"
            for j in range(len(padded) - 2):
                add("c:" + padded[j:j + 3], 0.25)
        return feats

    def fit(self, texts: list[str]) -> "HashingEmbedder":
        df = np.zeros(self.dim, dtype=np.float32)
        for t in texts:
            for idx in self._features(t):
                df[idx] += 1
        self.idf = np.log((1 + len(texts)) / (1 + df)).astype(np.float32) + 1.0
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, t in enumerate(texts):
            for idx, v in self._features(t).items():
                out[r, idx] = np.sign(v) * np.log1p(abs(v))
        out *= self.idf
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-8)
