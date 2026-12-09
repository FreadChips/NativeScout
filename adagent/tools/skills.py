"""Skills：按需加载的领域工作流说明（progressive disclosure）。

System prompt 里只放每个 skill 的一行名称 + 描述 + 适用场景（几十个 token）；
模型判断需要时调用 load_skill 把完整说明拉进上下文。好处：
  * 上下文开销与 skill 数量基本无关，可以积累很多领域经验而不撑爆 prompt；
  * Skill 是纯 Markdown，产品/运营同学也能维护，迭代不需要改代码。
思路与 Claude Code / Agent Skills 一致：SKILL 元数据常驻，正文按需加载。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from adagent.config import SKILLS_DIR


@dataclass
class Skill:
    name: str
    description: str
    when_to_use: str
    body: str


def load_skills(directory: Path = SKILLS_DIR) -> dict[str, Skill]:
    skills = {}
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        m = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S)
        if not m:
            continue
        meta = dict(line.split(":", 1) for line in m.group(1).splitlines() if ":" in line)
        meta = {k.strip(): v.strip() for k, v in meta.items()}
        skills[meta["name"]] = Skill(meta["name"], meta.get("description", ""), meta.get("when_to_use", ""), m.group(2).strip())
    return skills


def skills_index(skills: dict[str, Skill]) -> str:
    return "\n".join(f"- {s.name}: {s.description} Use when: {s.when_to_use}" for s in skills.values())
