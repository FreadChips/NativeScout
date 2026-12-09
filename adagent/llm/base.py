"""LLM 抽象层：Provider 无关的消息 / 工具调用 / 用量结构。

内部消息格式沿用 Anthropic Messages API 的 content-block 形态（text / tool_use / tool_result），
因为它天然表达了「一次回复里多个并行工具调用」「工具结果回填」这些 Agent 循环的核心语义。

设计要点：
  * assistant 消息额外保存 `_raw`（provider 原始内容块）。对 Claude 来说，回复里的 thinking 块
    必须原样回传，否则会丢失推理上下文；我们规范化出的 content 只用于追踪和展示。
  * Harness 对历史消息坚持 append-only：不回头改写旧消息，对 prompt cache 和 thinking 都友好。
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any


class LLMError(RuntimeError):
    def __init__(self, kind: str, message: str):
        super().__init__(f"[{kind}] {message}")
        self.kind = kind


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    estimated: bool = False

    def add(self, other: "Usage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_write_tokens += other.cache_write_tokens
        self.estimated = self.estimated or other.estimated

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    stop_reason: str
    usage: Usage
    content: list[dict]                 # 规范化内容块（text / tool_use）
    raw_content: Any = None             # provider 原始内容块，回传给同一 provider
    model: str = ""
    latency_ms: float = 0.0
    parsed: dict | None = None          # 结构化输出（json_schema）解析结果
    thought: str = ""                   # 推理摘要/工具调用前的说明文字，仅用于展示


@dataclass
class SystemBlock:
    """System prompt 分段：稳定段（cache=True）放前面，易变段放后面 —— prompt cache 是前缀匹配。"""
    text: str
    cache: bool = False
    name: str = ""


class LLMClient(ABC):
    name: str = "base"
    model: str = ""

    @abstractmethod
    async def complete(self, *, system: list[SystemBlock], messages: list[dict], tools: list[dict] | None = None,
                       json_schema: dict | None = None, max_tokens: int = 8000, purpose: str = "",
                       effort: str | None = None) -> LLMResponse:
        ...


# ---------------------------------------------------------------- message helpers
def user_message(text: str) -> dict:
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def assistant_message(resp: LLMResponse) -> dict:
    return {"role": "assistant", "content": resp.content, "_raw": resp.raw_content}


def tool_results_message(results: list[tuple[str, str, bool]]) -> dict:
    """同一轮的所有工具结果必须放在同一条 user 消息里返回（拆开会让模型逐渐不再并行调用工具）。"""
    return {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": tid, "content": content, **({"is_error": True} if err else {})}
        for tid, content, err in results]}


def public_messages(messages: list[dict]) -> list[dict]:
    """去掉私有字段，便于序列化到 trace。"""
    return [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]


def message_text(m: dict) -> str:
    c = m.get("content")
    if isinstance(c, str):
        return c
    parts = []
    for b in c or []:
        if b.get("type") == "text":
            parts.append(b["text"])
        elif b.get("type") == "tool_use":
            parts.append(json.dumps(b.get("input"), ensure_ascii=False))
        elif b.get("type") == "tool_result":
            parts.append(b["content"] if isinstance(b["content"], str) else json.dumps(b["content"], ensure_ascii=False))
    return "\n".join(parts)


@dataclass
class LLMStats:
    calls: int = 0
    usage: Usage = field(default_factory=Usage)
    latency_ms: float = 0.0
