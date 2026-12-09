"""品牌安全（Brand Safety）分级检查 —— 两级级联。

* fast_check：入库阶段对「全量」内容跑，只看文案 + ASR 文本，规则/小模型，便宜但召回有限；
* deep_check：检索阶段只对「候选短名单」跑，额外看画面描述（关键帧 VLM 输出、OCR 贴纸），
  真实系统里是多模态大模型调用，贵但准。

级联的意义：海量内容上全跑多模态大模型成本不可接受；先用便宜的过滤掉大部分，
再在最终要交付给客户的少量结果上做精检。评测里可以看到去掉 deep_check（no_critic 变体）后违规率上升。
"""
from __future__ import annotations

import re

from adagent.taxonomy import RISK_ORDER, SAFETY_ISSUES

FAST_PATTERNS = {
    "profanity": [r"f\*+cking", r"sh\*t"],
    "alcohol": [r"glass of wine", r"\bbeers?\b"],
    "medical_claim": [r"cured my", r"lost \d+ pounds"],
    "dangerous_stunt": [r"jumped off the roof", r"don't try this at home"],
    "engagement_bait": [r"comment yes", r"follow to win", r"#giveaway"],
}
DEEP_EXTRA = {  # 只有看画面（VLM/OCR）才能发现的信号
    "profanity": [r"f\*{3}ing"],
    "alcohol": [r"beer bottle", r"wine glasses"],
    "medical_claim": [r"cures acne", r"lose \d+ ?lbs"],
    "dangerous_stunt": [r"rooftop ledge", r"moving car"],
    "engagement_bait": [r"follow \+ comment to win"],
}


def _scan(text: str, patterns: dict[str, list[str]]) -> list[str]:
    low = text.lower()
    return [issue for issue, pats in patterns.items() if any(re.search(p, low) for p in pats)]


def tier_of(issues: list[str]) -> str:
    if not issues:
        return "none"
    return max((SAFETY_ISSUES[i]["tier"] for i in issues), key=lambda t: RISK_ORDER[t])


def fast_check(caption: str, transcript: str) -> dict:
    issues = _scan(caption + "\n" + transcript, FAST_PATTERNS)
    return {"tier": tier_of(issues), "issues": issues, "checked_by": "fast_text"}


def deep_check(caption: str, transcript: str, frames: list[str]) -> dict:
    merged = {k: FAST_PATTERNS[k] + DEEP_EXTRA.get(k, []) for k in FAST_PATTERNS}
    issues = _scan(caption + "\n" + transcript + "\n" + "\n".join(frames), merged)
    return {"tier": tier_of(issues), "issues": issues, "checked_by": "deep_multimodal"}


def passes(tier: str, tolerance: str = "strict") -> bool:
    """strict：只接受 none/low；moderate：额外接受 medium 中的酒精类（由调用方判断）。"""
    return RISK_ORDER[tier] <= (RISK_ORDER["low"] if tolerance == "strict" else RISK_ORDER["medium"])
