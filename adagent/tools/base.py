"""工具运行时：注册、参数校验、超时、重试、缓存、并行执行、结果压缩、追踪。

把这些横切关注点放在工具层统一处理，而不是散落在每个工具里——这是 Agent Harness 工程化的核心之一：
  * 校验失败 / 工具异常不抛给框架，而是以 is_error 的 tool_result 回给模型，让模型自我纠正；
  * 超时 + 有限次重试（只对可重试错误）保证单个慢工具不会拖垮整轮；
  * 纯函数型工具做 LRU 缓存（同一会话里重复检索很常见）；
  * 结果在「写入上下文之前」就压缩/截断（write-time compression），而不是事后改写历史。
"""
from __future__ import annotations

import asyncio
import inspect
import json
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

from adagent.llm.base import ToolCall
from adagent.observability.tracing import METRICS


class ToolError(Exception):
    """业务错误：直接把信息返回给模型（不重试）。"""


class ToolTransientError(Exception):
    """瞬时错误（下游超时、限流等）：按退避策略重试。"""


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    handler: Callable[..., Any]
    timeout_s: float | None = None
    cacheable: bool = False
    retries: int = 1
    terminal: bool = False
    max_result_chars: int = 7000

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


@dataclass
class ToolResult:
    call_id: str
    name: str
    content: str
    is_error: bool
    latency_ms: float
    cached: bool = False
    data: Any = None


_PY_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}


def validate(schema: dict, value: Any, path: str = "$") -> list[str]:
    """够用的 JSON-Schema 子集校验：type / enum / required / properties / additionalProperties / items / min/max。"""
    errs: list[str] = []
    t = schema.get("type")
    if t:
        py = _PY_TYPES[t]
        if not isinstance(value, py) or (t in ("integer", "number") and isinstance(value, bool)):
            return [f"{path}: expected {t}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errs.append(f"{path}: {value!r} not in allowed values {schema['enum'][:12]}{'...' if len(schema['enum']) > 12 else ''}")
    if t in ("integer", "number"):
        if "minimum" in schema and value < schema["minimum"]:
            errs.append(f"{path}: must be >= {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errs.append(f"{path}: must be <= {schema['maximum']}")
    if t == "object":
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            if req not in value:
                errs.append(f"{path}.{req}: required")
        for k, v in value.items():
            if k in props:
                errs += validate(props[k], v, f"{path}.{k}")
            elif schema.get("additionalProperties") is False:
                errs.append(f"{path}.{k}: unknown field")
    if t == "array":
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errs.append(f"{path}: at most {schema['maxItems']} items")
        if "items" in schema:
            for i, v in enumerate(value):
                errs += validate(schema["items"], v, f"{path}[{i}]")
    return errs


def _compact(obj: Any, limit: int) -> str:
    s = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str)
    if len(s) <= limit:
        return s
    return s[:limit] + f"…[truncated {len(s) - limit} chars; narrow the request or page with exclude_ids]"


class ToolRegistry:
    def __init__(self, tools: list[Tool], cache_size: int = 256):
        self.tools = {t.name: t for t in tools}
        self._cache: OrderedDict[str, ToolResult] = OrderedDict()
        self._cache_size = cache_size

    def names(self) -> list[str]:
        return list(self.tools)

    def schemas(self) -> list[dict]:
        # 工具列表保持确定性顺序：prompt cache 是前缀匹配，工具定义渲染在 system 之前
        return [self.tools[n].schema() for n in self.tools]

    async def execute(self, call: ToolCall, ctx: Any) -> ToolResult:
        tool = self.tools.get(call.name)
        t0 = time.perf_counter()
        tracer = getattr(ctx, "tracer", None)
        if tool is None:
            return ToolResult(call.id, call.name, f"Unknown tool '{call.name}'. Available: {', '.join(self.tools)}", True, 0.0)
        errs = validate(tool.input_schema, call.input)
        if errs:
            METRICS.incr(f"tool.{call.name}.invalid_args")
            return ToolResult(call.id, call.name, "Invalid arguments:\n- " + "\n- ".join(errs[:8]), True, 0.0)
        key = f"{call.name}:{getattr(ctx, 'cache_scope', '')}:{json.dumps(call.input, sort_keys=True)}"
        if tool.cacheable and key in self._cache:
            self._cache.move_to_end(key)
            hit = self._cache[key]
            METRICS.incr(f"tool.{call.name}.cache_hit")
            return ToolResult(call.id, call.name, hit.content, hit.is_error, 0.0, cached=True, data=hit.data)

        span_cm = tracer.span(call.name, kind="tool", args=call.input) if tracer else _null()
        with span_cm:
            attempt, last_err = 0, ""
            while True:
                try:
                    if inspect.iscoroutinefunction(tool.handler):
                        coro = tool.handler(call.input, ctx)
                    else:
                        coro = asyncio.to_thread(tool.handler, call.input, ctx)
                    data = await asyncio.wait_for(coro, timeout=tool.timeout_s) if tool.timeout_s else await coro
                    res = ToolResult(call.id, call.name, _compact(data, tool.max_result_chars), False,
                                     (time.perf_counter() - t0) * 1000, data=data)
                    break
                except ToolError as e:
                    res = ToolResult(call.id, call.name, f"Error: {e}", True, (time.perf_counter() - t0) * 1000)
                    break
                except (ToolTransientError, asyncio.TimeoutError) as e:
                    last_err = f"{type(e).__name__}: {e}"
                    if attempt >= tool.retries:
                        res = ToolResult(call.id, call.name, f"Error after {attempt + 1} attempts: {last_err}", True,
                                         (time.perf_counter() - t0) * 1000)
                        break
                    await asyncio.sleep(0.2 * 2 ** attempt)
                    attempt += 1
                except Exception as e:  # 未预期异常也不让整个 Agent 崩掉
                    res = ToolResult(call.id, call.name, f"Internal tool error: {type(e).__name__}: {e}", True,
                                     (time.perf_counter() - t0) * 1000)
                    break
        if tool.cacheable and not res.is_error:
            self._cache[key] = res
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return res

    async def execute_many(self, calls: list[ToolCall], ctx: Any, parallel: bool = True) -> list[ToolResult]:
        if parallel and len(calls) > 1:
            return list(await asyncio.gather(*(self.execute(c, ctx) for c in calls)))
        return [await self.execute(c, ctx) for c in calls]


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False
