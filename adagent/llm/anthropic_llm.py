"""Claude 适配器（官方 anthropic SDK，Messages API）。

要点：
  * 默认模型 claude-opus-5-5；可用环境变量 ADAGENT_MODEL 覆盖。
  * Opus 5.5 的 thinking 始终开启（adaptive），不传 thinking 参数；用 output_config.effort 控制推理深度，
    不同子任务用不同 effort（意图解析/评审用 low，ReAct 主循环用 medium）——成本和质量按环节调优。
  * 结构化输出用 output_config.format（json_schema），保证返回合法 JSON。
  * 开启服务端 refusal fallback（beta）：安全分类器拒答时由服务端自动换模型重试。
  * System prompt 的稳定段打 cache_control，配合确定性的工具列表，最大化 prompt cache 命中。
  * 不手写重试：SDK 默认对 429/5xx/超时自动重试（max_retries）。
"""
from __future__ import annotations

import json
import os
import time

import anthropic

from adagent.llm.base import LLMClient, LLMError, LLMResponse, SystemBlock, ToolCall, Usage

FALLBACK_BETA = "server-side-fallback-2026-07-01"
DEFAULT_EFFORT = {"intent": "low", "plan": "low", "critic": "low", "extract": "low", "react": "medium", "judge": "medium"}


class AnthropicLLM(LLMClient):
    name = "anthropic"

    def __init__(self, model: str | None = None, effort: dict[str, str] | None = None, use_fallbacks: bool = True):
        self.model = model or os.getenv("ADAGENT_MODEL", "claude-opus-5-5")
        self.effort = {**DEFAULT_EFFORT, **(effort or {})}
        self.use_fallbacks = use_fallbacks
        self.client = anthropic.AsyncAnthropic(max_retries=2, timeout=180.0)

    @staticmethod
    def _to_api(m: dict) -> dict:
        # assistant 消息优先回传 provider 原始内容（包含 thinking 块），保证推理上下文完整
        content = m["_raw"] if m.get("_raw") is not None else m["content"]
        return {"role": m["role"], "content": content}

    async def complete(self, *, system: list[SystemBlock], messages: list[dict], tools: list[dict] | None = None,
                       json_schema: dict | None = None, max_tokens: int = 8000, purpose: str = "",
                       effort: str | None = None) -> LLMResponse:
        system_blocks = [{"type": "text", "text": b.text, **({"cache_control": {"type": "ephemeral"}} if b.cache else {})}
                         for b in system if b.text]
        output_config: dict = {"effort": effort or self.effort.get(purpose, "medium")}
        if json_schema:
            output_config["format"] = {"type": "json_schema", "schema": json_schema}
        kwargs: dict = dict(model=self.model, max_tokens=max_tokens, system=system_blocks,
                            messages=[self._to_api(m) for m in messages], output_config=output_config)
        if tools:
            kwargs["tools"] = tools
        if self.use_fallbacks:
            kwargs.update(betas=[FALLBACK_BETA], fallbacks="default")

        t0 = time.perf_counter()
        try:
            resp = await self.client.beta.messages.create(**kwargs)
        except anthropic.AuthenticationError as e:
            raise LLMError("auth", "Claude 认证失败：请运行 `ant auth login` 或设置 ANTHROPIC_API_KEY") from e
        except anthropic.BadRequestError as e:
            raise LLMError("bad_request", e.message) from e
        except anthropic.RateLimitError as e:
            raise LLMError("rate_limit", "重试后仍被限流") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"http_{e.status_code}", e.message) from e
        except anthropic.APIConnectionError as e:
            raise LLMError("connection", str(e)) from e
        latency = (time.perf_counter() - t0) * 1000

        if resp.stop_reason == "refusal":
            cat = getattr(resp.stop_details, "category", None) if resp.stop_details else None
            raise LLMError("refusal", f"模型拒答（category={cat}）")

        text_parts, tool_calls, content = [], [], []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
                content.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                args = block.input if isinstance(block.input, dict) else json.loads(block.input or "{}")
                tool_calls.append(ToolCall(id=block.id, name=block.name, input=args))
                content.append({"type": "tool_use", "id": block.id, "name": block.name, "input": args})
        text = "".join(text_parts)
        u = resp.usage
        usage = Usage(input_tokens=u.input_tokens or 0, output_tokens=u.output_tokens or 0,
                      cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
                      cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0)
        parsed = None
        if json_schema and text:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as e:
                raise LLMError("bad_json", f"结构化输出解析失败: {e}") from e
        if resp.stop_reason == "max_tokens" and not tool_calls and not parsed:
            raise LLMError("max_tokens", "输出被 max_tokens 截断")
        return LLMResponse(text=text, tool_calls=tool_calls, stop_reason=resp.stop_reason or "", usage=usage,
                           content=content, raw_content=resp.content, model=resp.model, latency_ms=latency,
                           parsed=parsed, thought=text if tool_calls else "")
