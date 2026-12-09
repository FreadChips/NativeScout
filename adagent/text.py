"""文本工具：分词、稳定哈希、SimHash 近重复检测。"""
from __future__ import annotations

import re
import zlib

_TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = set("""a an the and or of to in on for with is it this that i my me you your we our are was be been
at by from as so but just if not do does did its it's im am have has had they them their there here what when
which who how all any some one very really okay ok let lets let's s t""".split())


def stem(tok: str) -> str:
    """极简词干化：只去掉英文复数 s，足够应对 sneaker/sneakers 这类情况。"""
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    toks = _TOKEN_RE.findall(text.lower())
    return [stem(t) for t in toks if keep_stopwords or t not in STOPWORDS]


def stable_hash(s: str) -> int:
    """Python 内置 hash() 每个进程随机化，索引需要跨进程稳定，所以用 crc32。"""
    return zlib.crc32(s.encode("utf-8"))


def simhash(text: str, bits: int = 64) -> int:
    """SimHash：把文本映射成 64 位指纹，相似文本的指纹汉明距离小。用于海量内容的近重复（搬运）检测。"""
    toks = tokenize(text, keep_stopwords=True)
    shingles = [" ".join(toks[i:i + 3]) for i in range(max(1, len(toks) - 2))]
    v = [0] * bits
    for sh in shingles:
        h = zlib.crc32(sh.encode()) | (zlib.adler32(sh.encode()) << 32)
        for i in range(bits):
            v[i] += 1 if (h >> i) & 1 else -1
    out = 0
    for i in range(bits):
        if v[i] > 0:
            out |= 1 << i
    return out


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def contains_cjk(s: str) -> bool:
    return any("一" <= ch <= "鿿" for ch in s)


def estimate_tokens(text: str) -> int:
    """粗略 token 估算（英文约 4 字符/token，中文约 1.5 字符/token），Mock 模式和上下文预算用。"""
    cjk = sum(1 for ch in text if "一" <= ch <= "鿿")
    return int(cjk / 1.5 + (len(text) - cjk) / 4) + 1
