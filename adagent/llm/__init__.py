"""LLM 客户端工厂。

mode:
  * mock      —— 离线确定性策略模型，无需凭证，评测可复现
  * anthropic —— Claude（官方 SDK）
  * auto      —— 检测到 Claude 凭证则用 anthropic，否则 mock
"""
from __future__ import annotations

import os
from pathlib import Path

from adagent.llm.base import LLMClient


def has_claude_credentials() -> bool:
    if os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN") or os.getenv("ANTHROPIC_PROFILE"):
        return True
    # `ant auth login` 会把 OAuth profile 写到 ~/.config/anthropic/，SDK 的零参构造函数会自动读取
    return (Path.home() / ".config" / "anthropic").exists()


def get_llm(mode: str | None = None) -> LLMClient:
    mode = (mode or os.getenv("ADAGENT_LLM", "auto")).lower()
    if mode == "auto":
        mode = "anthropic" if has_claude_credentials() else "mock"
    if mode == "anthropic":
        from adagent.llm.anthropic_llm import AnthropicLLM
        return AnthropicLLM()
    from adagent.llm.mock_llm import MockLLM
    return MockLLM()
