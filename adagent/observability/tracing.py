"""可观测性：Trace（嵌套 span）+ 事件流 + 指标。

* Span 通过 contextvars 维护父子关系：asyncio.gather 并行的工具调用会各自挂在正确的父 span 下；
* 事件（event）实时推给前端（SSE），让用户看到 Agent 每一步在做什么——这是 Agent 产品体验的一部分；
* 指标（Metrics）进程内聚合：调用次数、错误数、缓存命中、延迟 P50/P95，暴露在 /api/metrics。
生产环境可以把 span 导出为 OpenTelemetry 格式接 Jaeger / Grafana Tempo。
"""
from __future__ import annotations

import contextvars
import json
import time
import uuid
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

_current: contextvars.ContextVar["Span | None"] = contextvars.ContextVar("current_span", default=None)


@dataclass
class Span:
    id: str
    parent_id: str | None
    name: str
    kind: str
    start_ms: float
    end_ms: float = 0.0
    status: str = "ok"
    error: str = ""
    attrs: dict = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        return round(self.end_ms - self.start_ms, 2)


class Tracer:
    def __init__(self, run_id: str | None = None, listener: Callable[[dict], Any] | None = None):
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.listener = listener
        self.spans: list[Span] = []
        self.events: list[dict] = []
        self._t0 = time.perf_counter()

    def now_ms(self) -> float:
        return round((time.perf_counter() - self._t0) * 1000, 2)

    @contextmanager
    def span(self, name: str, kind: str = "internal", **attrs):
        parent = _current.get()
        s = Span(id=uuid.uuid4().hex[:8], parent_id=parent.id if parent else None, name=name, kind=kind,
                 start_ms=self.now_ms(), attrs=attrs)
        token = _current.set(s)
        try:
            yield s
        except Exception as e:
            s.status, s.error = "error", f"{type(e).__name__}: {e}"
            raise
        finally:
            s.end_ms = self.now_ms()
            _current.reset(token)
            self.spans.append(s)
            METRICS.observe(f"{kind}.{name}", s.duration_ms, error=s.status == "error")

    def emit(self, type_: str, **data) -> None:
        ev = {"type": type_, "t_ms": self.now_ms(), **data}
        self.events.append(ev)
        if self.listener:
            self.listener(ev)

    def export(self) -> dict:
        return {"run_id": self.run_id, "spans": [asdict(s) | {"duration_ms": s.duration_ms} for s in self.spans],
                "events": self.events}

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.run_id}.json"
        path.write_text(json.dumps(self.export(), ensure_ascii=False, default=str), encoding="utf-8")
        return path


class Metrics:
    def __init__(self) -> None:
        self.counts: dict[str, int] = defaultdict(int)
        self.errors: dict[str, int] = defaultdict(int)
        self.latency: dict[str, list[float]] = defaultdict(list)

    def observe(self, key: str, ms: float, error: bool = False) -> None:
        self.counts[key] += 1
        if error:
            self.errors[key] += 1
        lat = self.latency[key]
        lat.append(ms)
        if len(lat) > 2000:      # 只保留最近样本，避免内存无限增长
            del lat[:1000]

    def incr(self, key: str, n: int = 1) -> None:
        self.counts[key] += n

    def snapshot(self) -> dict:
        out = {}
        for key, n in sorted(self.counts.items()):
            lat = sorted(self.latency.get(key, []))
            row: dict = {"count": n, "errors": self.errors.get(key, 0)}
            if lat:
                row |= {"p50_ms": round(lat[len(lat) // 2], 2), "p95_ms": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 2)}
            out[key] = row
        return out


METRICS = Metrics()
