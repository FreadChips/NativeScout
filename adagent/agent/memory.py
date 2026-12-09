"""Memory：短期（会话）记忆 + 长期（广告主画像）记忆。

* 短期记忆 SessionMemory：多轮对话里的上一轮 brief、已展示结果。支持「再来几个，只要英国的」这类追问：
  意图模块拿到上一轮 brief 做增量修改，Harness 把已展示的 id 强制排除。
* 长期记忆 AdvertiserMemory：跨会话持久化的广告主偏好（点赞/点踩/屏蔽达人/偏好形式）。
  - 写入策略：只有用户的「显式反馈」才写入，不把模型的推测写进长期记忆（避免记忆污染、错误自我强化）；
  - 读取策略：摘要成几行文本注入 prompt（软偏好），屏蔽名单在工具层强制生效（硬约束）；
  - 生效位置：rerank 时对点赞过的达人/形式加分。
"""
from __future__ import annotations

import json
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from adagent.taxonomy import FORMATS


@dataclass
class SessionMemory:
    session_id: str
    turns: list[dict] = field(default_factory=list)     # [{query, brief, result_ids}]

    @property
    def last_brief(self) -> dict | None:
        for t in reversed(self.turns):
            if t.get("brief") and not t["brief"].get("needs_clarification"):
                return t["brief"]
        return None

    @property
    def shown_ids(self) -> list[str]:
        return [i for t in self.turns for i in t.get("result_ids", [])]

    def add_turn(self, query: str, brief: dict | None, result_ids: list[str]) -> None:
        self.turns.append({"query": query, "brief": brief, "result_ids": result_ids})


@dataclass
class AdvertiserProfile:
    advertiser_id: str
    liked: list[str] = field(default_factory=list)            # creative ids
    disliked: list[str] = field(default_factory=list)
    liked_creators: Counter = field(default_factory=Counter)
    liked_formats: Counter = field(default_factory=Counter)
    blocked_creators: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class AdvertiserMemory:
    def __init__(self, path: Path, advertiser_id: str = "demo_brand"):
        self.path = path
        self.advertiser_id = advertiser_id
        self._lock = threading.Lock()
        self.profile = AdvertiserProfile(advertiser_id)
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8")).get(advertiser_id)
            if data:
                self.profile = AdvertiserProfile(
                    advertiser_id, data.get("liked", []), data.get("disliked", []), Counter(data.get("liked_creators", {})),
                    Counter(data.get("liked_formats", {})), data.get("blocked_creators", []), data.get("notes", []))

    def _as_dict(self) -> dict:
        # 注意：不能直接 dataclasses.asdict —— 它会用 Counter((k, v) 元组…) 重建 Counter，把元组当成元素计数
        p = self.profile
        return {"advertiser_id": p.advertiser_id, "liked": list(p.liked), "disliked": list(p.disliked),
                "liked_creators": dict(p.liked_creators), "liked_formats": dict(p.liked_formats),
                "blocked_creators": list(p.blocked_creators), "notes": list(p.notes)}

    def save(self) -> None:
        with self._lock:
            all_data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
            all_data[self.advertiser_id] = self._as_dict()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(all_data, ensure_ascii=False, indent=1), encoding="utf-8")

    def feedback(self, creative: dict, action: str) -> None:
        """action ∈ like | dislike | block_creator。只有显式反馈会写入长期记忆。"""
        p, cid, handle, fmt = self.profile, creative["id"], creative["creator"]["handle"], creative["tags"]["format"]
        if action == "like":
            if cid not in p.liked:
                p.liked.append(cid)
                p.liked_creators[handle] += 1
                if fmt:
                    p.liked_formats[fmt] += 1
            if cid in p.disliked:
                p.disliked.remove(cid)
        elif action == "dislike":
            if cid not in p.disliked:
                p.disliked.append(cid)
            if cid in p.liked:
                p.liked.remove(cid)
        elif action == "block_creator":
            if handle not in p.blocked_creators:
                p.blocked_creators.append(handle)
        self.save()

    def reset(self) -> None:
        self.profile = AdvertiserProfile(self.advertiser_id)
        self.save()

    def boost(self, creative: dict) -> float:
        """rerank 用的偏好加成（0~1）。"""
        p = self.profile
        if creative["id"] in p.disliked:
            return 0.0
        s = 0.0
        if p.liked_creators.get(creative["creator"]["handle"]):
            s += 0.6
        if creative["tags"]["format"] and p.liked_formats.get(creative["tags"]["format"]):
            s += 0.4 * min(1.0, p.liked_formats[creative["tags"]["format"]] / 3)
        return min(1.0, s)

    def prompt_summary(self) -> str:
        p = self.profile
        if not (p.liked or p.disliked or p.blocked_creators):
            return "(no long-term preferences recorded yet)"
        lines = []
        if p.liked_formats:
            lines.append("Preferred formats (from likes): " + ", ".join(f"{FORMATS[f]['label']}/{f}×{n}" for f, n in p.liked_formats.most_common(4)))
        if p.liked_creators:
            lines.append("Creators the advertiser liked before: " + ", ".join(h for h, _ in p.liked_creators.most_common(5)))
        if p.blocked_creators:
            lines.append("Blocked creators (enforced by the search tool): " + ", ".join(p.blocked_creators))
        if p.disliked:
            lines.append(f"{len(p.disliked)} creatives were disliked before (never resurface them).")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        d = self._as_dict()
        d["summary"] = self.prompt_summary()
        return d
