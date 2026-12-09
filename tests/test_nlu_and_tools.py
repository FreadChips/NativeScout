import asyncio

from adagent.agent.memory import AdvertiserMemory
from adagent.agent.state import ToolContext, normalize_brief
from adagent.config import variant
from adagent.llm.base import ToolCall
from adagent.nlu import parse_query
from adagent.observability.tracing import Tracer
from adagent.tools.base import Tool, ToolRegistry, ToolTransientError
from adagent.tools.catalog import build_registry
from adagent.tools.skills import load_skills


def test_parse_chinese_query():
    b = parse_query("无线耳机的对比测评，粉丝10万以上的科技达人，东南亚")
    assert b["product"] == "wireless_earbuds" and b["category"] == "tech"
    assert b["formats"] == ["comparison"] and b["min_followers"] == 100_000
    assert set(b["regions"]) == {"SG", "PH", "MY", "ID", "TH", "VN"}


def test_parse_english_range_and_longest_match():
    b = parse_query("gaming headset unboxing from creators with 50k-500k followers in the US")
    assert b["product"] == "gaming_headset"          # 不会被 "headset"/"earbuds" 之类短词抢走
    assert (b["min_followers"], b["max_followers"]) == (50_000, 500_000) and b["regions"] == ["US"]


def test_refine_and_clarify():
    prev = parse_query("帮我找美国达人的护肤精华开箱视频")
    r = parse_query("再来几个，只要英国的", prev)
    assert r["intent_type"] == "refine" and r["product"] == "serum" and r["regions"] == ["UK"]
    c = parse_query("帮我找点好视频", prev)
    assert c["needs_clarification"] and c["clarifying_question"]


def test_normalize_brief_fixes_bad_llm_output():
    b, fixes = normalize_brief({"product": "serum", "category": "tech", "regions": ["US", "MARS"], "k": 99,
                                "min_followers": 500_000, "max_followers": 1000})
    assert b["category"] == "beauty" and b["regions"] == ["US"] and b["k"] == 20
    assert (b["min_followers"], b["max_followers"]) == (1000, 500_000) and fixes


def _ctx(store, tmp_path=None, memory=None):
    return ToolContext(store=store, config=variant("full"), tracer=Tracer(), brief={"k": 8}, memory=memory)


def test_invalid_args_returned_to_model(store):
    reg = build_registry(store, variant("full"), load_skills())
    r = asyncio.run(reg.execute(ToolCall("1", "search_creatives", {"query": "x", "filters": {"regions": ["MARS"]}}), _ctx(store)))
    assert r.is_error and "not in allowed values" in r.content


def test_submit_rejects_unseen_ids(store):
    reg = build_registry(store, variant("full"), load_skills())
    ctx = _ctx(store)
    some_id = store.items[0]["id"]
    r = asyncio.run(reg.execute(ToolCall("1", "submit_results", {"items": [{"id": some_id, "reason": "x"}], "summary": ""}), ctx))
    assert r.is_error and "never returned" in r.content


def test_memory_blocklist_enforced_in_tool_layer(store, tmp_path):
    mem = AdvertiserMemory(tmp_path / "mem.json")
    reg = build_registry(store, variant("full"), load_skills())
    args = {"query": "serum honest review", "filters": {"product": "serum"}}
    first = asyncio.run(reg.execute(ToolCall("1", "search_creatives", args), _ctx(store, memory=mem))).data["results"][0]
    mem.feedback(store.by_id[first["id"]], "block_creator")
    again = asyncio.run(reg.execute(ToolCall("2", "search_creatives", args), _ctx(store, memory=mem))).data
    assert first["creator"] not in {c["creator"] for c in again["results"]}
    assert again["harness_enforced"]["blocked_creators"] == [first["creator"]]


def test_transient_errors_are_retried():
    calls = {"n": 0}

    def flaky(args, ctx):
        calls["n"] += 1
        if calls["n"] < 2:
            raise ToolTransientError("upstream 503")
        return {"ok": True}

    reg = ToolRegistry([Tool("flaky", "", {"type": "object", "properties": {}}, flaky, retries=2)])
    r = asyncio.run(reg.execute(ToolCall("1", "flaky", {}), None))
    assert not r.is_error and calls["n"] == 2


def test_like_feedback_persists_and_boosts(store, tmp_path):
    path = tmp_path / "mem.json"
    mem = AdvertiserMemory(path)
    it = store.items[0]
    mem.feedback(it, "like")
    reloaded = AdvertiserMemory(path)                     # 跨会话持久化
    assert reloaded.profile.liked == [it["id"]] and reloaded.profile.liked_creators[it["creator"]["handle"]] == 1
    assert reloaded.boost(it) > 0
    if it["tags"]["format"]:
        assert "Preferred formats" in reloaded.prompt_summary()
