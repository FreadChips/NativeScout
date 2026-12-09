"""Orchestrator：多 Agent 搜索框架的主流程（Harness 的核心）。

    ┌────────┐ clarify ┌─────┐
    │ intent ├────────▶│ END │                     （single_agent 变体：直接从 search 开始）
    └───┬────┘         └─────┘
        ▼
    ┌────────┐     ┌──────────────────────┐     ┌────────┐ pass  ┌──────────┐
    │  plan  ├────▶│ search (ReAct + tools)├────▶│ critic ├──────▶│ finalize │
    └────────┘     └──────────▲───────────┘     └───┬────┘       └──────────┘
                              └──── revise(反馈) ───┘

* intent：LLM 结构化输出 SearchBrief（失败降级到规则解析）；
* plan：子查询分解 + 推荐 skills；
* search：ReAct 循环（并行工具调用、上下文预算、步数上限、未提交提醒）；
* critic：代码硬校验 + LLM 软评审，不通过则把结构化反馈追加到 search 的对话里重来；
* finalize：兜底剔除违规项、组装结果、写会话记忆、统计成本与延迟。
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from adagent.agent import prompts
from adagent.agent.critic import build_feedback, hard_checks, rule_review
from adagent.agent.graph import END, StateGraph
from adagent.agent.memory import AdvertiserMemory, SessionMemory
from adagent.agent.planner import SMALL_SPACE, rule_plan
from adagent.agent.state import BRIEF_SCHEMA, ToolContext, hard_filters, normalize_brief
from adagent.config import DATA_DIR, HarnessConfig
from adagent.index.store import CreativeStore, SearchFilters
from adagent.llm.base import (LLMClient, LLMError, LLMResponse, SystemBlock, Usage, assistant_message, message_text,
                              tool_results_message, user_message)
from adagent.nlu import parse_query
from adagent.observability.tracing import Tracer
from adagent.text import estimate_tokens
from adagent.tools.base import ToolRegistry
from adagent.tools.catalog import build_registry, card
from adagent.tools.skills import load_skills, skills_index


@dataclass
class RunState:
    query: str
    session: SessionMemory
    ctx: ToolContext
    brief: dict | None = None
    plan: dict | None = None
    messages: list[dict] = field(default_factory=list)
    system: list[SystemBlock] = field(default_factory=list)
    critic_rounds: int = 0
    verdicts: list[dict] = field(default_factory=list)
    clarification: str | None = None
    result: dict | None = None
    react_steps: int = 0
    pending_feedback: str | None = None
    warnings: list[str] = field(default_factory=list)
    rejected_all: set[str] = field(default_factory=set)
    registry: ToolRegistry | None = None
    usage: Usage = field(default_factory=Usage)
    llm_calls: int = 0
    tool_calls: int = 0
    tool_errors: int = 0


class Orchestrator:
    def __init__(self, store: CreativeStore, llm: LLMClient, config: HarnessConfig,
                 memory: AdvertiserMemory | None = None, save_traces: bool = False):
        self.store, self.llm, self.config, self.memory = store, llm, config, memory
        self.skills = load_skills() if config.use_skills else {}
        self.skills_idx = skills_index(self.skills) if self.skills else ""
        self.save_traces = save_traces
        self.graph = self._build_graph()

    # ------------------------------------------------------------------ graph
    def _build_graph(self) -> StateGraph:
        c = self.config
        g = StateGraph()
        if c.use_intent:
            g.add_node("intent", self._intent)
        if c.use_planner:
            g.add_node("plan", self._plan)
        g.add_node("search", self._search)
        if c.use_critic:
            g.add_node("critic", self._critic)
        g.add_node("finalize", self._finalize)
        after_intent = "plan" if c.use_planner else "search"
        if c.use_intent:
            g.add_conditional_edges("intent", lambda s: END if s.clarification else after_intent)
        if c.use_planner:
            g.add_edge("plan", "search")
        g.add_edge("search", "critic" if c.use_critic else "finalize")
        if c.use_critic:
            g.add_conditional_edges("critic", lambda s: "search" if s.pending_feedback else "finalize")
        g.add_edge("finalize", END)
        return g

    # ------------------------------------------------------------------ public API
    async def run(self, query: str, session: SessionMemory | None = None, listener: Callable[[dict], Any] | None = None) -> dict:
        session = session or SessionMemory(uuid.uuid4().hex[:8])
        tracer = Tracer(listener=listener)
        registry = build_registry(self.store, self.config, self.skills)
        ctx = ToolContext(store=self.store, config=self.config, tracer=tracer, memory=self.memory if self.config.use_memory else None,
                          cache_scope=tracer.run_id)
        state = RunState(query=query, session=session, ctx=ctx, registry=registry)
        t0 = time.perf_counter()
        tracer.emit("run_start", query=query, config=self.config.to_dict(), llm={"provider": self.llm.name, "model": self.llm.model},
                    graph=self.graph.describe(), session_turns=len(session.turns))
        status = "ok"
        try:
            with tracer.span("run", kind="agent", query=query):
                state = await self.graph.run(state, on_node=lambda n, ev: tracer.emit(f"node_{ev}", node=n))
        except Exception as e:  # 兜底：任何未预期异常都返回结构化错误而不是 500
            status = "error"
            tracer.emit("error", message=f"{type(e).__name__}: {e}")
            state.warnings.append(f"run failed: {e}")
        latency = (time.perf_counter() - t0) * 1000
        stats = {"latency_ms": round(latency, 1), "llm_calls": state.llm_calls, "tool_calls": state.tool_calls,
                 "tool_errors": state.tool_errors, "react_steps": state.react_steps, "critic_rounds": state.critic_rounds,
                 "usage": state.usage.to_dict(), "working_set": len(ctx.pool), "status": status}
        out = {"run_id": tracer.run_id, "query": query, "status": status if not state.clarification else "clarify",
               "clarification": state.clarification, "brief": state.brief, "plan": state.plan,
               "items": (state.result or {}).get("items", []), "summary": (state.result or {}).get("summary", ""),
               "verdicts": state.verdicts, "warnings": state.warnings, "stats": stats, "config": self.config.name,
               "llm": {"provider": self.llm.name, "model": self.llm.model}, "session_id": session.session_id}
        tracer.emit("run_end", stats=stats, status=out["status"])
        if self.save_traces:
            tracer.save(DATA_DIR / "traces")
        out["trace"] = tracer.export()
        return out

    # ------------------------------------------------------------------ LLM wrapper
    async def _llm(self, s: RunState, purpose: str, **kw) -> LLMResponse:
        with s.ctx.tracer.span(purpose, kind="llm", provider=self.llm.name) as sp:
            resp = await self.llm.complete(purpose=purpose, **kw)
            sp.attrs.update(usage=resp.usage.to_dict(), latency_ms=round(resp.latency_ms, 1))
        s.llm_calls += 1
        s.usage.add(resp.usage)
        return resp

    # ------------------------------------------------------------------ nodes
    async def _intent(self, s: RunState) -> RunState:
        tracer = s.ctx.tracer
        prev = s.session.last_brief
        mem = self.memory.prompt_summary() if (self.memory and self.config.use_memory) else None
        degraded = False
        try:
            resp = await self._llm(s, "intent", system=[SystemBlock(prompts.INTENT_SYSTEM, cache=True, name="intent")],
                                   messages=[user_message(prompts.intent_user(s.query, prev, mem))],
                                   json_schema=BRIEF_SCHEMA, max_tokens=4000)
            raw = resp.parsed or {}
        except LLMError as e:          # 降级：LLM 不可用时退化为规则解析，保证服务可用
            degraded = True
            s.warnings.append(f"intent degraded to rules: {e}")
            raw = parse_query(s.query, prev)
        brief, fixes = normalize_brief(raw)
        s.brief = brief
        s.ctx.brief = brief
        if brief["intent_type"] == "refine":
            s.ctx.exclude_ids = s.session.shown_ids
        tracer.emit("intent", brief=brief, fixes=fixes, degraded=degraded, refine_excludes=len(s.ctx.exclude_ids))
        if brief["needs_clarification"]:
            s.clarification = brief["clarifying_question"] or "能再具体说说产品和目标市场吗？"
            s.session.add_turn(s.query, brief, [])
            tracer.emit("clarify", question=s.clarification)
        return s

    async def _plan(self, s: RunState) -> RunState:
        tracer = s.ctx.tracer
        # 规划前的廉价探测：硬过滤后还剩多少候选（一次向量化 mask 计数，微秒级）。把它作为上下文喂给规划器。
        space = int(self.store.mask(SearchFilters.from_dict(hard_filters(s.brief))).sum())
        if space <= SMALL_SPACE:
            # 路由：小搜索空间的最优计划就是「每种形式一路聚焦查询」，确定性规则即可，省掉一次 LLM 调用。
            # （迭代记录：评测显示自适应规划后 full 与 no_planner 质量持平，但 full 多花一次规划调用，见 docs/ITERATION_LOG.md）
            plan = rule_plan(s.brief, list(self.skills), space)
            plan["route"] = "rule (small search space)"
            plan["search_space"] = space
            s.plan = plan
            tracer.emit("plan", **plan)
            return s
        try:
            resp = await self._llm(s, "plan", system=[SystemBlock(prompts.PLAN_SYSTEM, cache=True, name="plan")],
                                   messages=[user_message(prompts.plan_user(s.brief, self.skills_idx, space))],
                                   json_schema=prompts.PLAN_SCHEMA, max_tokens=2000)
            plan = resp.parsed or {}
            plan["subqueries"] = [q for q in plan.get("subqueries", []) if isinstance(q, str) and q.strip()][:4]
            if not plan["subqueries"]:
                raise LLMError("empty_plan", "planner returned no subqueries")
        except LLMError as e:
            s.warnings.append(f"planner degraded to rules: {e}")
            plan = rule_plan(s.brief, list(self.skills), space)
        plan["skills"] = [x for x in plan.get("skills", []) if x in self.skills]
        plan["search_space"] = space
        plan.setdefault("route", "llm")
        s.plan = plan
        tracer.emit("plan", **plan)
        return s

    def _react_system(self, s: RunState) -> list[SystemBlock]:
        mem = self.memory.prompt_summary() if (self.memory and self.config.use_memory) else None
        return [SystemBlock(prompts.REACT_STABLE, cache=True, name="react_stable"),
                SystemBlock(prompts.react_volatile(s.brief, s.plan, mem, self.skills_idx or None), name="react_volatile")]

    async def _search(self, s: RunState) -> RunState:
        """ReAct 主循环。首次进入时初始化对话；被 critic 打回时在原对话后追加反馈（append-only）。"""
        tracer, ctx, cfg = s.ctx.tracer, s.ctx, self.config
        if not s.messages:
            s.system = self._react_system(s)
            k = int((s.brief or {}).get("k") or 8)
            s.messages = [user_message(prompts.react_user(s.query, k))]
        if s.pending_feedback:
            s.messages.append(user_message(s.pending_feedback))
            s.pending_feedback = None
        ctx.submitted = None
        tools = s.registry.schemas()
        nudged = False
        for _ in range(cfg.max_react_steps):
            s.react_steps += 1
            self._maybe_compact(s)
            try:
                resp = await self._llm(s, "react", system=s.system, messages=s.messages, tools=tools, max_tokens=16000)
            except LLMError as e:
                s.warnings.append(f"react step failed: {e}")
                tracer.emit("error", message=str(e), node="search")
                break
            tracer.emit("llm_step", step=s.react_steps, thought=resp.thought or resp.text[:400],
                        tool_calls=[{"id": t.id, "name": t.name, "input": t.input} for t in resp.tool_calls],
                        usage=resp.usage.to_dict(), latency_ms=round(resp.latency_ms, 1))
            s.messages.append(assistant_message(resp))
            if not resp.tool_calls:
                if nudged:
                    break
                nudged = True       # Harness 提醒：模型没提交就想结束
                s.messages.append(user_message("<harness_reminder>Finish by calling submit_results with your shortlist.</harness_reminder>"))
                continue
            results = await s.registry.execute_many(resp.tool_calls, ctx, parallel=cfg.parallel_tools)
            s.tool_calls += len(results)
            s.tool_errors += sum(r.is_error for r in results)
            for r in results:
                tracer.emit("tool_result", call_id=r.call_id, name=r.name, is_error=r.is_error, cached=r.cached,
                            latency_ms=round(r.latency_ms, 1), preview=_preview(r))
            s.messages.append(tool_results_message([(r.call_id, r.content, r.is_error) for r in results]))
            if ctx.submitted is not None:
                break
        if ctx.submitted is None:
            s.warnings.append("search ended without submit_results; falling back to best of working set")
            ranked = [x["id"] for x in ctx.reranked] or sorted(ctx.pool, key=lambda i: -ctx.pool[i]["match"])
            k = int((s.brief or {}).get("k") or 8)
            ctx.submitted = {"items": [{"id": i, "reason": "fallback (agent did not submit)"} for i in ranked[:k]], "summary": ""}
        return s

    def _maybe_compact(self, s: RunState) -> None:
        """上下文预算：超出后把工作记忆（检索过的查询、已加载 skill、Top 候选卡片）摘要成一条消息，开启新 episode。
        候选本体在 ToolContext 里，不会丢——这就是把状态放在上下文之外的好处。"""
        budget = self.config.context_budget_tokens
        est = sum(estimate_tokens(b.text) for b in s.system) + sum(estimate_tokens(message_text(m)) for m in s.messages)
        if est <= budget:
            return
        ctx = s.ctx
        top = sorted(ctx.pool, key=lambda i: -ctx.pool[i]["match"])[:15]
        searched = sorted({q for rec in ctx.pool.values() for q in rec["queries"]})
        wm = {"searched": searched, "skills": ctx.loaded_skills, "top_candidates": [card(self.store.by_id[i], ctx.pool[i]["match"]) for i in top],
              "checked_safety": {i: r["pass"] for i, r in ctx.safety.items()}, "vetted_creators": list(ctx.profiles)}
        first = message_text(s.messages[0])
        s.messages = [user_message(first + "\n<working_memory>" + json.dumps(wm, ensure_ascii=False) + "</working_memory>\n"
                                   "Context was compacted; continue from this working memory.")]
        ctx.tracer.emit("context_compacted", estimated_tokens=est, budget=budget, kept_candidates=len(top))

    async def _critic(self, s: RunState) -> RunState:
        tracer, ctx = s.ctx.tracer, s.ctx
        brief = s.brief or parse_query(s.query)
        items = (ctx.submitted or {}).get("items", [])
        ids = [x["id"] for x in items if x["id"] in self.store.by_id]
        k = int(brief.get("k") or 8)
        with tracer.span("critic.hard_checks", kind="guardrail"):
            hard = hard_checks(brief, ids, self.store)["violations"]
        cards = [card(self.store.by_id[i]) for i in ids if i not in hard]
        try:
            resp = await self._llm(s, "critic", system=[SystemBlock(prompts.CRITIC_SYSTEM, cache=True, name="critic")],
                                   messages=[user_message(prompts.critic_user(brief, cards))],
                                   json_schema=prompts.CRITIC_SCHEMA, max_tokens=4000)
            soft = resp.parsed or {}
        except LLMError as e:
            s.warnings.append(f"critic soft review degraded to rules: {e}")
            soft = rule_review(brief, cards)
        rejected = dict(hard)
        for sc in soft.get("item_scores", []):
            if sc.get("score") == 0 and sc.get("id") in ids:
                rejected.setdefault(sc["id"], []).append("off-brief: " + sc.get("reason", ""))
        weak = [sc["id"] for sc in soft.get("item_scores", []) if sc.get("score") == 1]
        # 缺口只按「仍然合格」的候选算：已被拒的、深检没过的都不算可用，否则小市场会被无意义地反复打回
        s.rejected_all.update(rejected)
        unavailable = s.rejected_all | {i for i, r in ctx.safety.items() if r.get("pass") is False}
        available = sum(1 for i in ctx.pool if i not in unavailable)
        shortfall = max(0, min(k, available) - (len(ids) - len(rejected)))
        # 数量不足只追问一次：搜索 Agent 可能有意剔除了（如达人审核不达标）评审看不到原因的候选，再要也没有
        ask_more = shortfall > 0 and not any(v["shortfall"] > 0 for v in s.verdicts)
        verdict = "pass" if not rejected and not ask_more else "revise"
        s.critic_rounds += 1
        rec = {"round": s.critic_rounds, "verdict": verdict, "rejected": rejected, "weak": weak, "shortfall": shortfall,
               "soft_feedback": soft.get("feedback", "")}
        s.verdicts.append(rec)
        tracer.emit("critic", **rec)
        if verdict == "revise" and s.critic_rounds <= self.config.max_critic_rounds:
            s.pending_feedback = build_feedback(rejected, weak, shortfall)
        else:
            s.pending_feedback = None
            if rejected:   # 最后一道防线：打回次数用完仍有违规，由 Harness 直接剔除
                ctx.submitted["items"] = [x for x in items if x["id"] not in rejected]
                s.warnings.append(f"harness removed {len(rejected)} item(s) that still violated constraints after {s.critic_rounds} review round(s)")
        return s

    async def _finalize(self, s: RunState) -> RunState:
        ctx = s.ctx
        sub = ctx.submitted or {"items": [], "summary": ""}
        items = []
        for rank, x in enumerate(sub["items"], 1):
            it = self.store.by_id.get(x["id"])
            if not it:
                continue
            items.append({"rank": rank, "reason": x.get("reason", ""), "match": ctx.pool.get(x["id"], {}).get("match"),
                          "deep_safety": ctx.safety.get(x["id"]), **_public_item(it)})
        s.result = {"items": items, "summary": sub.get("summary", "")}
        s.session.add_turn(s.query, s.brief, [i["id"] for i in items])
        ctx.tracer.emit("final", items=[{"id": i["id"], "rank": i["rank"], "reason": i["reason"]} for i in items], summary=s.result["summary"])
        return s


def _public_item(it: dict) -> dict:
    return {k: v for k, v in it.items() if k != "index_text"}


def _preview(r) -> str:
    d = r.data
    if r.is_error:
        return r.content[:300]
    if r.name == "search_creatives" and isinstance(d, dict):
        return f"返回 {d['returned']} 条（过滤后候选 {d['matched_after_filters']}，工作集 {d['working_set_size']}）"
    if r.name == "rerank_candidates" and isinstance(d, dict):
        return f"精排 {d['considered']} 条 → Top {len(d['ranked'])}" + (f"，剔除 {len(d['dropped'])} 条未过安全检查" if d["dropped"] else "")
    if r.name == "check_brand_safety" and isinstance(d, list):
        fails = [x["id"] for x in d if not x.get("pass", True)]
        return f"深检 {len(d)} 条，{len(fails)} 条不通过" + (f"：{', '.join(fails[:5])}" if fails else "")
    if r.name == "get_creator_profile" and isinstance(d, list):
        bad = [p["handle"] for p in d if p.get("authenticity", 1) < 0.6 or p.get("brand_deals_90d", 0) > 6]
        return f"{len(d)} 位达人画像" + (f"，{len(bad)} 位不达标：{', '.join(bad)}" if bad else "，全部达标")
    if r.name == "load_skill":
        return str(d).splitlines()[0][:80]
    if r.name == "submit_results" and isinstance(d, dict):
        return f"提交 {d.get('count')} 条"
    if r.name == "analyze_trends" and isinstance(d, dict):
        top = ", ".join(f"{f['value']}({f['avg_ad_score']})" for f in d.get("formats", [])[:3])
        return f"{d['segment']['creatives']} 条样本；表现最好的形式：{top}"
    return r.content[:200]
