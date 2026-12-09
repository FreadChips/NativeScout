"""NativeScout Web 服务：FastAPI + SSE 实时推送 Agent 执行轨迹。

    python -m adagent.server.app            # http://127.0.0.1:8000
    ADAGENT_LLM=anthropic python -m adagent.server.app

接口：
  POST /api/search      SSE 流：intent / plan / llm_step / tool_result / critic / final / result
  POST /api/feedback    点赞 / 点踩 / 屏蔽达人 → 写入长期记忆
  GET  /api/memory      广告主长期记忆；POST /api/memory/reset 清空
  GET  /api/creative/{id}
  GET  /api/mining      挖掘链路报告
  GET  /api/eval        最新评测报告 + 迭代历史；POST /api/eval/run 重新跑（仅 Mock，几秒）
  GET  /api/metrics     运行时指标（工具/LLM 调用次数、P50/P95、缓存命中）
"""
from __future__ import annotations

import asyncio
import json
import os
import runpy
import sys
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from adagent.agent.memory import AdvertiserMemory, SessionMemory
from adagent.agent.orchestrator import Orchestrator
from adagent.config import DATA_DIR, REPORTS_DIR, ROOT, VARIANTS, variant
from adagent.index.store import CreativeStore
from adagent.llm import get_llm
from adagent.observability.tracing import METRICS

STATIC = Path(__file__).parent / "static"
EXAMPLES = [
    {"q": "帮我找美国达人的护肤精华开箱或测评视频，产品露出要明显", "tag": "多约束·中文"},
    {"q": "Authentic camping tent setup tutorials from US or UK outdoor creators with 50k-500k followers", "tag": "达人审核"},
    {"q": "protein powder before and after transformation videos", "tag": "受监管品类"},
    {"q": "air fryer recipe videos for the UK market", "tag": "评审打回"},
    {"q": "最近家居品类什么内容效果好？", "tag": "趋势洞察"},
    {"q": "帮我找点好视频", "tag": "需澄清"},
]
FOLLOWUPS = ["再来几个", "只要粉丝少一点的达人", "换成英国市场"]


def _ensure_data() -> None:
    if not (DATA_DIR / "creatives.jsonl").exists():
        print("[nativescout] building demo data (first run)…")
        runpy.run_path(str(DATA_DIR / "generate_corpus.py"), run_name="__main__")
        from adagent.mining.pipeline import run as run_pipeline
        asyncio.run(run_pipeline(verbose=True))


_ensure_data()
STORE = CreativeStore.load(DATA_DIR / "creatives.jsonl")
LLM = get_llm()
MEMORY = AdvertiserMemory(DATA_DIR / "memory" / "advertisers.json")
ORCHS: dict[str, Orchestrator] = {}
SESSIONS: dict[str, SessionMemory] = {}
app = FastAPI(title="NativeScout")


def orch(name: str) -> Orchestrator:
    if name not in VARIANTS:
        raise HTTPException(400, f"unknown variant {name}")
    if name not in ORCHS:
        ORCHS[name] = Orchestrator(STORE, LLM, variant(name), memory=MEMORY, save_traces=True)
    return ORCHS[name]


class SearchReq(BaseModel):
    query: str
    session_id: str | None = None
    variant: str = "full"
    pace_ms: int = 0           # 仅前端回放节奏：Mock 模式几十毫秒就跑完，加一点间隔方便观察轨迹


class FeedbackReq(BaseModel):
    creative_id: str
    action: str                # like | dislike | block_creator


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/info")
def info() -> dict:
    return {"llm": {"provider": LLM.name, "model": LLM.model}, "library_size": len(STORE), "variants": list(VARIANTS),
            "examples": EXAMPLES, "followups": FOLLOWUPS, "graph": orch("full").graph.describe()}


@app.post("/api/search")
async def search(req: SearchReq) -> StreamingResponse:
    if not req.query.strip():
        raise HTTPException(400, "empty query")
    sid = req.session_id or uuid.uuid4().hex[:10]
    session = SESSIONS.setdefault(sid, SessionMemory(sid))
    o = orch(req.variant)
    queue: asyncio.Queue = asyncio.Queue()

    async def runner() -> None:
        try:
            res = await o.run(req.query, session, listener=queue.put_nowait)
            res.pop("trace", None)
            queue.put_nowait({"type": "result", "result": res})
        except Exception as e:  # noqa: BLE001
            queue.put_nowait({"type": "error", "message": f"{type(e).__name__}: {e}"})
        finally:
            queue.put_nowait(None)

    task = asyncio.create_task(runner())

    async def stream():
        yield f"data: {json.dumps({'type': 'session', 'session_id': sid})}\n\n"
        while True:
            ev = await queue.get()
            if ev is None:
                break
            if req.pace_ms and ev.get("type") in ("node_start", "intent", "plan", "llm_step", "tool_result", "critic", "final"):
                await asyncio.sleep(min(req.pace_ms, 600) / 1000)
            yield f"data: {json.dumps(ev, ensure_ascii=False, default=str)}\n\n"
        await task

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/api/session/reset")
def reset_session(body: dict) -> dict:
    SESSIONS.pop(body.get("session_id", ""), None)
    return {"ok": True}


@app.post("/api/feedback")
def feedback(req: FeedbackReq) -> dict:
    it = STORE.by_id.get(req.creative_id)
    if not it or req.action not in ("like", "dislike", "block_creator"):
        raise HTTPException(400, "bad feedback")
    MEMORY.feedback(it, req.action)
    return MEMORY.to_dict()


@app.get("/api/memory")
def memory() -> dict:
    return MEMORY.to_dict()


@app.post("/api/memory/reset")
def memory_reset() -> dict:
    MEMORY.reset()
    return MEMORY.to_dict()


@app.get("/api/creative/{cid}")
def creative(cid: str) -> dict:
    it = STORE.by_id.get(cid)
    if not it:
        raise HTTPException(404)
    return {k: v for k, v in it.items() if k != "index_text"}


@app.get("/api/mining")
def mining() -> dict:
    path = DATA_DIR / "mining_report.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _light_report(r: dict) -> dict:
    return {**{k: v for k, v in r.items() if k != "variants"},
            "variants": [{"variant": v["variant"], "summary": v["summary"], "config": v["config"],
                          "per_query": [{k: q.get(k) for k in ("id", "query", "status", "metrics", "violations", "clarify_correct",
                                                               "critic_rounds", "relevant_available")} for q in v["per_query"]]}
                         for v in r["variants"]]}


@app.get("/api/eval")
def eval_report() -> dict:
    latest = REPORTS_DIR / "latest.json"
    history = []
    for p in sorted(REPORTS_DIR.glob("iteration*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        full = next((v["summary"] for v in r["variants"] if v["variant"] == "full"), None)
        nop = next((v["summary"] for v in r["variants"] if v["variant"] == "no_planner"), None)
        history.append({"name": p.stem, "full": full, "no_planner": nop})
    return {"latest": _light_report(json.loads(latest.read_text(encoding="utf-8"))) if latest.exists() else None,
            "history": history}


@app.post("/api/eval/run")
async def eval_run() -> dict:
    if LLM.name != "mock":
        raise HTTPException(400, "页面上只允许重跑 Mock 评测；真实 LLM 评测请用命令行（会产生费用）")
    from adagent.harness import runner

    class Args:
        variants, llm, concurrency, limit, judge = "all", "mock", 4, 0, False
    await runner.main_async(Args)
    return eval_report()


@app.get("/api/metrics")
def metrics() -> dict:
    return METRICS.snapshot()


def main() -> None:
    import uvicorn
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    port = int(os.getenv("PORT", "8000"))
    print(f"[nativescout] LLM={LLM.name}/{LLM.model} library={len(STORE)} → http://127.0.0.1:{port}  (root={ROOT})")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
