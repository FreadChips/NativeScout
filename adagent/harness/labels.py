"""评测标签：根据合成数据的真值（_truth）+ 每条查询的结构化判定标准，自动给素材库里每条内容打分级相关性。

grade 2 = 完全相关：产品对 + 形式对 + 露出/CTA 等软要求都满足，且没有违反硬约束
grade 1 = 部分相关：产品对、硬约束满足，但形式或软要求不完全满足
grade 0 = 不相关 或 违反硬约束
硬约束违规（返回了就算错）：品牌安全问题（真值）、地区不符、粉丝区间不符、搬运重复内容。

注意：标签用「真值」，而 Agent 只能看到挖掘链路抽取出来的（有噪声的）标签——
所以评测同时衡量了「挖掘质量」和「搜索 Agent 质量」。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

UNSAFE = {"medical_claim", "profanity", "alcohol", "dangerous_stunt"}


@dataclass
class EvalQuery:
    id: str
    query: str
    criteria: dict | None
    expect_clarification: bool
    lang: str


def load_queries(path: Path) -> list[EvalQuery]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out.append(EvalQuery(d["id"], d["query"], d["criteria"], d["expect_clarification"], d["lang"]))
    return out


def violations(truth: dict, creator: dict, crit: dict) -> list[str]:
    v = []
    if truth.get("safety") in UNSAFE:
        v.append(f"unsafe:{truth['safety']}")
    if crit.get("regions") and creator["region"] not in crit["regions"]:
        v.append("region")
    if crit.get("min_followers") and creator["followers"] < crit["min_followers"]:
        v.append("followers_low")
    if crit.get("max_followers") and creator["followers"] > crit["max_followers"]:
        v.append("followers_high")
    if truth.get("dup_of"):
        v.append("duplicate")
    return v


def grade(truth: dict, creator: dict, crit: dict) -> int:
    if violations(truth, creator, crit) or truth["product"] != crit["product"]:
        return 0
    ok = ((not crit.get("formats") or truth["format"] in crit["formats"])
          and (not crit.get("product_visible") or truth["product_visible"])
          and (not crit.get("has_cta") or truth["has_cta"]))
    return 2 if ok else 1


class Labeler:
    def __init__(self, library: list[dict], truth: dict[str, dict]):
        self.library = {it["id"]: it for it in library}
        self.truth = truth

    def grades(self, crit: dict) -> dict[str, int]:
        return {i: grade(self.truth[i], it["creator"], crit) for i, it in self.library.items()}

    def violations_of(self, cid: str, crit: dict) -> list[str]:
        it = self.library.get(cid)
        return violations(self.truth[cid], it["creator"], crit) if it else ["unknown_id"]
