import asyncio

from adagent.agent.memory import SessionMemory
from adagent.agent.orchestrator import Orchestrator
from adagent.config import variant
from adagent.llm.base import LLMError
from adagent.llm.mock_llm import MockLLM
from adagent.mining.safety import deep_check

Q = "帮我找美国达人的护肤精华开箱或测评视频，产品露出要明显"


def run(store, query, cfg="full", llm=None, session=None, **overrides):
    return asyncio.run(Orchestrator(store, llm or MockLLM(), variant(cfg, **overrides)).run(query, session))


def test_full_pipeline_returns_safe_on_brief_results(store):
    r = run(store, Q)
    assert r["status"] == "ok" and len(r["items"]) == 8
    for it in r["items"]:
        assert it["creator"]["region"] == "US" and it["tags"]["product"] == "serum"
        assert deep_check(it["caption"], it["transcript"], it["frames"])["tier"] in ("none", "low")
    types = [e["type"] for e in r["trace"]["events"]]
    for t in ("intent", "plan", "llm_step", "tool_result", "critic", "final"):
        assert t in types
    # 规划的多路子查询在同一轮里并行发出
    first_search = next(e for e in r["trace"]["events"] if e["type"] == "llm_step" and any(t["name"] == "search_creatives" for t in e["tool_calls"]))
    assert len(first_search["tool_calls"]) >= 2


def test_ambiguous_query_asks_for_clarification(store):
    r = run(store, "I need some content for my campaign")
    assert r["status"] == "clarify" and r["clarification"] and not r["items"]


def test_critic_catches_what_fast_check_missed(store):
    # 关掉 skills → 搜索 Agent 不会主动做深度安全检查，只能靠 critic 兜底
    r = run(store, "air fryer recipe videos for the UK market", use_skills=False)
    assert r["verdicts"] and any("brand safety" in " ".join(v) for vd in r["verdicts"] for v in vd["rejected"].values())
    for it in r["items"]:
        assert deep_check(it["caption"], it["transcript"], it["frames"])["tier"] in ("none", "low")


def test_refine_turn_excludes_shown_items(store):
    sess = SessionMemory("t")
    first = run(store, "猫玩具的搞笑短剧内容", session=sess)
    second = run(store, "再来几个", session=sess)
    assert second["brief"]["intent_type"] == "refine"
    assert not ({i["id"] for i in first["items"]} & {i["id"] for i in second["items"]})


def test_context_compaction_keeps_working(store):
    r = run(store, Q, context_budget_tokens=1500)
    assert any(e["type"] == "context_compacted" for e in r["trace"]["events"])
    assert len(r["items"]) >= 5


class FlakyIntentLLM(MockLLM):
    async def complete(self, **kw):
        if kw.get("purpose") == "intent":
            raise LLMError("connection", "simulated outage")
        return await super().complete(**kw)


def test_llm_outage_degrades_gracefully(store):
    r = run(store, Q, llm=FlakyIntentLLM())
    assert r["status"] == "ok" and r["items"]
    assert any("degraded" in w for w in r["warnings"])
