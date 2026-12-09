"""创意标签抽取：从多模态文档（文案 + ASR + 关键帧描述）中识别投放相关属性。

两种实现，输出同一份 schema（TAG_SCHEMA）：
  * RuleExtractor：关键词/正则，零成本、可解释，但对没见过的表达方式召回差；
  * LLMExtractor：把多模态文档 + JSON Schema 交给 LLM 做结构化抽取，泛化好但有成本。
挖掘链路默认用规则跑全量，可以对抽样（--llm-sample）走 LLM，并与真值对比两者的准确率。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
from pathlib import Path

from adagent.llm.base import LLMClient, SystemBlock, user_message
from adagent.taxonomy import FORMATS, HOOKS, PRODUCTS

TAG_SCHEMA = {
    "type": "object",
    "properties": {
        "product": {"type": "string", "enum": [""] + list(PRODUCTS)},
        "format": {"type": "string", "enum": [""] + list(FORMATS)},
        "hook": {"type": "string", "enum": [""] + list(HOOKS)},
        "product_visible": {"type": "boolean"},
        "has_cta": {"type": "boolean"},
        "sponsored": {"type": "boolean"},
    },
    "required": ["product", "format", "hook", "product_visible", "has_cta", "sponsored"],
    "additionalProperties": False,
}

FORMAT_PATTERNS = {
    "unboxing": [r"unbox", r"just arrived", r"shipping box", r"finally arrived"],
    "review": [r"honest review", r"\breview\b", r"worth it", r"tested it"],
    "tutorial": [r"tutorial", r"step by step", r"step one", r"step 1", r"how to use", r"how i use", r"tips you need"],
    "before_after": [r"before and after", r"before & after", r"split screen", r"the after", r"transformation"],
    "grwm": [r"get ready with me", r"\bgrwm\b", r"at a mirror getting ready"],
    "vlog": [r"day in my life", r"spend the day", r"handheld footage", r"cozy day"],
    "skit": [r"\(skit\)", r"acting out", r"roommate", r"owner knows this", r"me and my"],
    "comparison": [r"\bvs\b", r"compare", r"side by side", r"showdown", r"which wins"],
    "haul": [r"\bhaul\b", r"everything i bought", r"shopping bags"],
    "recipe": [r"recipe", r"let's make", r"ingredients"],
    "asmr": [r"asmr", r"no talking", r"satisfying"],
}
VISIBLE_POS = [r"clearly visible", r"fills the frame", r"product shot", r"up to the camera"]
VISIBLE_NEG = [r"briefly glimpsed", r"out of frame"]
CTA_PATTERNS = [r"link in bio", r"use my code", r"shop link", r"link below", r"% off", r"grab yours"]


def multimodal_document(post: dict) -> str:
    """把感知层输出拼成给 LLM 看的「多模态文档」。真实系统中 frames 来自 VLM 对关键帧的描述。"""
    frames = "\n".join(f"  [frame {i}] {f}" for i, f in enumerate(post["frames"]))
    return (f"CAPTION: {post['caption']}\nAUDIO: {post['audio']}\nTRANSCRIPT (ASR): {post['transcript']}\n"
            f"KEYFRAMES (VLM descriptions + on-screen text):\n{frames}")


class RuleExtractor:
    name = "rules"

    def extract(self, post: dict) -> dict:
        text_main = (post["caption"] + " " + post["transcript"]).lower()
        frames = " ".join(post["frames"]).lower()
        full = text_main + " " + frames
        # 产品：同义词计数，取出现最多者
        best, best_n = "", 0
        for pid, p in PRODUCTS.items():
            n = sum(len(re.findall(r"(?<![a-z])" + re.escape(s) + r"(?:s|es)?(?![a-z])", text_main)) * (1 + 0.1 * len(s))
                    for s in p["en"])
            if n > best_n:
                best, best_n = pid, n
        # 形式：模式命中计数
        fmt_scores = {f: sum(1 for p in pats if re.search(p, full)) for f, pats in FORMAT_PATTERNS.items()}
        fmt = max(fmt_scores, key=fmt_scores.get) if max(fmt_scores.values()) > 0 else ""
        return {
            "product": best, "format": fmt, "hook": detect_hook(post["transcript"]),
            "product_visible": any(re.search(p, frames) for p in VISIBLE_POS) and not any(re.search(p, frames) for p in VISIBLE_NEG),
            "has_cta": any(re.search(p, text_main + " " + frames) for p in CTA_PATTERNS),
            "sponsored": any(t in ("ad", "sponsored") for t in post.get("hashtags", [])),
        }


def detect_hook(transcript: str) -> str:
    m = re.match(r"^(.*?[.?!])(\s|$)", transcript.strip())
    first = (m.group(1) if m else transcript).strip()
    low = first.lower()
    if low.startswith("(trending"):
        return "trend_audio"
    if low.startswith("pov"):
        return "pov"
    if re.search(r"if you struggle|tired of", low):
        return "problem_solution"
    if re.match(r"^\d+ (reasons|things)", low):
        return "listicle"
    if re.search(r"wait for the reveal|watch what happens", low):
        return "visual_reveal"
    if re.search(r"changed my|best .* ever|never go back", low):
        return "bold_claim"
    if first.endswith("?"):
        return "question"
    return ""


class LLMExtractor:
    """LLM 结构化抽取：并发受信号量控制 + 按内容哈希缓存（重复跑不重复花钱）。"""
    name = "llm"
    SYSTEM = ("You label short-form creator videos for an ads team. You receive a multimodal document (caption, ASR "
              "transcript, keyframe descriptions produced by a vision model). Fill every field strictly from evidence in the "
              "document. product_visible = the product is clearly shown on screen (not just mentioned). has_cta = an explicit "
              "purchase call-to-action (link, code, shop). sponsored = disclosed paid partnership (#ad/#sponsored). Use '' when unknown.")

    def __init__(self, llm: LLMClient, concurrency: int = 8, cache_path: Path | None = None):
        self.llm, self.sem = llm, asyncio.Semaphore(concurrency)
        self.cache_path = cache_path
        self.cache: dict[str, dict] = {}
        if cache_path and cache_path.exists():
            self.cache = json.loads(cache_path.read_text(encoding="utf-8"))
        self.calls = 0

    async def extract(self, post: dict) -> dict:
        doc = multimodal_document(post)
        key = hashlib.sha1(doc.encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        async with self.sem:
            resp = await self.llm.complete(system=[SystemBlock(self.SYSTEM, cache=True)], messages=[user_message(doc)],
                                           json_schema=TAG_SCHEMA, max_tokens=1024, purpose="extract")
        self.calls += 1
        self.cache[key] = resp.parsed or {}
        return self.cache[key]

    def save(self) -> None:
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache), encoding="utf-8")
