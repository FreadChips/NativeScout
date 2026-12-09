"""MockLLM：离线、确定性的「策略模型」。

它和真实 LLM 读取完全相同的输入（system prompt、消息历史、工具定义、工具结果），按固定策略产出
结构化输出或工具调用。目的：
  * 无需 API Key 就能完整演示 意图→规划→ReAct 工具循环→评审打回→修正 的全流程；
  * 评测完全可复现，Harness 各组件（规划、精排、评审…）的消融对比不受模型随机性干扰。
它不是「智能」本身：真实效果请接入 Claude（ADAGENT_LLM=anthropic）跑同一套评测。

注意它只能看到 prompt 里的信息（例如从 <brief> 标签解析需求），不会偷看真值或绕过工具。
"""
from __future__ import annotations

import json
import re
import time

from adagent.llm.base import LLMClient, LLMResponse, SystemBlock, ToolCall, Usage, message_text
from adagent.text import estimate_tokens


def _tag(text: str, tag: str) -> str | None:
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.S)
    return m.group(1).strip() if m else None


def _tag_json(text: str, tag: str):
    raw = _tag(text, tag)
    if raw is None or raw == "null":
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


class _History:
    """把消息历史解析成 ReAct 策略需要的状态（模型「回顾」自己做过什么、看到了什么）。"""

    def __init__(self, messages: list[dict]):
        self.calls: dict[str, tuple[str, dict]] = {}
        self.results: dict[str, tuple[object, bool]] = {}
        self.order: list[str] = []
        self.feedback: list[dict] = []
        self.feedback_pos: list[int] = []
        for idx, m in enumerate(messages):
            for b in m.get("content") if isinstance(m.get("content"), list) else []:
                if b.get("type") == "tool_use":
                    self.calls[b["id"]] = (b["name"], b.get("input") or {})
                    self.order.append(b["id"])
                elif b.get("type") == "tool_result":
                    content = b.get("content")
                    try:
                        data = json.loads(content) if isinstance(content, str) else content
                    except json.JSONDecodeError:
                        data = content
                    self.results[b["tool_use_id"]] = (data, bool(b.get("is_error")))
                elif b.get("type") == "text" and m["role"] == "user" and idx > 0:
                    fb = _tag_json(b["text"], "reviewer_feedback")
                    if fb is not None:
                        self.feedback.append(fb)
                        self.feedback_pos.append(len(self.order))
                    wm = _tag_json(b["text"], "working_memory")
                    if wm:   # 上下文压缩后的新 episode：从工作记忆摘要恢复状态
                        self.restored = wm

    def of(self, name: str) -> list[tuple[dict, object, bool]]:
        return [(self.calls[i][1], *self.results.get(i, (None, False))) for i in self.order if self.calls[i][0] == name]

    def last_submit_index(self) -> int:
        idx = [n for n, i in enumerate(self.order) if self.calls[i][0] == "submit_results"]
        return idx[-1] if idx else -1


class MockLLM(LLMClient):
    name = "mock"
    model = "mock-policy-v1"

    async def complete(self, *, system: list[SystemBlock], messages: list[dict], tools: list[dict] | None = None,
                       json_schema: dict | None = None, max_tokens: int = 8000, purpose: str = "",
                       effort: str | None = None) -> LLMResponse:
        t0 = time.perf_counter()
        sys_text = "\n\n".join(b.text for b in system)
        last_user = message_text(messages[-1]) if messages else ""
        if purpose == "intent":
            from adagent.nlu import parse_query
            parsed = parse_query(_tag(last_user, "user_query") or last_user, _tag_json(last_user, "previous_brief"))
            resp = self._json(parsed)
        elif purpose == "plan":
            from adagent.agent.planner import rule_plan
            idx = _tag(last_user, "skills_index") or ""
            names = re.findall(r"^- (\w+):", idx, re.M)
            space = _tag(last_user, "search_space")
            resp = self._json(rule_plan(_tag_json(last_user, "brief") or {}, names, int(space) if space and space.isdigit() else None))
        elif purpose == "critic":
            from adagent.agent.critic import rule_review
            resp = self._json(rule_review(_tag_json(last_user, "brief") or {}, _tag_json(last_user, "results") or []))
        elif purpose == "extract":
            resp = self._json(self._extract(last_user))
        elif purpose == "react":
            resp = self._react(sys_text, messages, tools or [])
        else:
            resp = self._json({"note": "mock has no policy for this purpose"})
        in_tok = estimate_tokens(sys_text) + sum(estimate_tokens(message_text(m)) for m in messages)
        in_tok += estimate_tokens(json.dumps(tools or [], ensure_ascii=False))
        out_tok = estimate_tokens(resp.text + json.dumps([c.input for c in resp.tool_calls], ensure_ascii=False))
        resp.usage = Usage(input_tokens=in_tok, output_tokens=out_tok, estimated=True)
        resp.latency_ms = (time.perf_counter() - t0) * 1000
        resp.model = self.model
        return resp

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _json(obj: dict) -> LLMResponse:
        text = json.dumps(obj, ensure_ascii=False)
        return LLMResponse(text=text, tool_calls=[], stop_reason="end_turn", usage=Usage(),
                           content=[{"type": "text", "text": text}], parsed=obj)

    @staticmethod
    def _act(thought: str, calls: list[tuple[str, dict]], step_hint: str) -> LLMResponse:
        tcs = [ToolCall(id=f"toolu_mock_{step_hint}_{i}", name=n, input=a) for i, (n, a) in enumerate(calls)]
        content = [{"type": "text", "text": thought}] + [{"type": "tool_use", "id": t.id, "name": t.name, "input": t.input} for t in tcs]
        return LLMResponse(text=thought, tool_calls=tcs, stop_reason="tool_use", usage=Usage(), content=content, thought=thought)

    @staticmethod
    def _extract(doc: str) -> dict:
        from adagent.mining.extract import RuleExtractor
        cap = re.search(r"CAPTION: (.*)", doc)
        tr = re.search(r"TRANSCRIPT \(ASR\): (.*)", doc)
        frames = re.findall(r"\[frame \d+\] (.*)", doc)
        caption = cap.group(1) if cap else ""
        post = {"caption": caption, "transcript": tr.group(1) if tr else "", "frames": frames,
                "hashtags": re.findall(r"#(\w+)", caption)}
        return RuleExtractor().extract(post)

    # ------------------------------------------------------------------ ReAct policy
    def _react(self, sys_text: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        from adagent.agent.planner import naive_query, recommended_skills
        from adagent.agent.state import hard_filters
        from adagent.nlu import parse_query
        from adagent.taxonomy import PRODUCTS

        names = {t["name"] for t in tools}
        brief = _tag_json(sys_text, "brief")
        plan = _tag_json(sys_text, "plan") or {}
        query = _tag(message_text(messages[0]), "user_query") or message_text(messages[0])
        if brief is None:                       # single-agent：没有上游意图/规划模块，自己读需求
            brief = parse_query(query)
            plan = {"subqueries": [naive_query(brief)]}
        k = int(brief.get("k") or 8)
        H = _History(messages)
        step = str(len(H.order))
        restored = getattr(H, "restored", None) or {}

        # 工作集（从搜索结果累积），以及各种校验信息
        pool: dict[str, dict] = {c["id"]: c for c in restored.get("top_candidates", [])}
        for _, res, err in H.of("search_creatives"):
            if not err and isinstance(res, dict):
                for c in res.get("results", []):
                    if c["id"] not in pool or c.get("match", 0) > pool[c["id"]].get("match", 0):
                        pool[c["id"]] = c
        skills = {a.get("name") for a, _, err in H.of("load_skill") if not err} | set(restored.get("skills", []))
        profiles = {p["handle"]: p for _, res, err in H.of("get_creator_profile") if not err and isinstance(res, list)
                    for p in res if "error" not in p}
        safety = {r["id"]: r for _, res, err in H.of("check_brand_safety") if not err and isinstance(res, list)
                  for r in res if "error" not in r}
        rejected = {i for fb in H.feedback for i in fb.get("rejected_ids", [])}
        weak = {i for fb in H.feedback for i in fb.get("weak_ids", [])}

        def bad_creator(handle: str) -> bool:
            p = profiles.get(handle)
            return bool(p) and (p["authenticity"] < 0.6 or p["brand_deals_90d"] > 6)

        def eligible() -> list[str]:
            ids = [i for i, c in pool.items() if i not in rejected and safety.get(i, {}).get("pass", True)
                   and not bad_creator(c["creator"])]
            return sorted(ids, key=lambda i: -pool[i].get("match", 0))

        # 1) 按需加载 skill
        if "load_skill" in names:
            todo = [s for s in recommended_skills(brief) if s not in skills and s in (plan.get("skills") or recommended_skills(brief))]
            if todo:
                return self._act(f"这个需求适用 {', '.join(todo)}，先加载技能说明，按里面的标准执行。",
                                 [("load_skill", {"name": s}) for s in todo], step)
        # 2) 趋势类需求先看大盘
        if brief.get("intent_type") == "trend" and "analyze_trends" in names and not H.of("analyze_trends") and brief.get("category"):
            args = {"category": brief["category"], **({"regions": brief["regions"]} if brief.get("regions") else {})}
            return self._act("这是趋势类问题，先看该品类/市场里哪些形式和钩子表现最好。", [("analyze_trends", args)], step)
        # 3) 并行执行规划好的子查询
        filters = hard_filters(brief)
        searched = {a.get("query") for a, _, _ in H.of("search_creatives")} | set(restored.get("searched", []))
        subqueries = plan.get("subqueries") or [naive_query(brief)]
        if brief.get("intent_type") == "trend" and H.of("analyze_trends"):
            res = H.of("analyze_trends")[0][1]
            if isinstance(res, dict):
                P = PRODUCTS.get(brief.get("product") or "")
                head = P["name"] if P else brief.get("category", "")
                subqueries = [f"{head} {f['value'].replace('_', ' ')}" for f in res.get("formats", [])[:2]] or subqueries
        pending = [q for q in subqueries if q not in searched]
        if pending and not (searched - set(subqueries)):
            return self._act(f"并行执行 {len(pending)} 路子查询；地区/粉丝量/风险等硬约束放进 filters。",
                             [("search_creatives", {"query": q, "filters": filters}) for q in pending], step)
        # 4) 候选不足 → 放宽软约束再搜一轮（硬约束不放宽）
        relaxed_done = bool(searched - set(subqueries))
        need = k + 2
        if len(eligible()) < need and not relaxed_done:
            P = PRODUCTS.get(brief.get("product") or "")
            relaxed = {k2: v for k2, v in filters.items() if k2 not in ("product_visible", "has_cta")}
            q = (P["en"][1] if P and len(P["en"]) > 1 else (P["name"] if P else brief.get("category", "creator video")))
            return self._act(f"合格候选只有 {len(eligible())} 条，少于需要的 {need} 条：保留硬约束，放宽软约束再检索一轮。",
                             [("search_creatives", {"query": q, "filters": relaxed, "top_k": 30})], step)
        # 5) 达人审核（creator_vetting）
        if "creator_vetting" in skills and "get_creator_profile" in names and not H.of("get_creator_profile"):
            handles = list(dict.fromkeys(pool[i]["creator"] for i in eligible()))[:8]
            if handles:
                return self._act("按 creator_vetting 标准批量拉取头部候选达人画像，剔除真实度低或商单过多的达人。",
                                 [("get_creator_profile", {"handles": handles})], step)
        # 6) 品牌安全深检（brand_safety_audit 或评审反馈涉及安全）
        safety_feedback = any("brand safety" in " ".join(sum(fb.get("reasons", {}).values(), [])) for fb in H.feedback)
        if "check_brand_safety" in names and ("brand_safety_audit" in skills or safety_feedback):
            todo = [i for i in eligible() if i not in safety][: 2 * k]
            if todo and (not H.of("check_brand_safety") or safety_feedback and len(H.of("check_brand_safety")) < 2):
                return self._act(f"对 {len(todo)} 条候选做多模态深度品牌安全检查（入库时只做了文本快检，贴纸/画面里的违规看不到）。",
                                 [("check_brand_safety", {"ids": todo, "risk_tolerance": brief.get("risk_tolerance", "strict")})], step)
        # 7) 精排（工作集变化后需要重排）
        elig = eligible()
        last_submit = H.last_submit_index()
        ranked = elig
        if "rerank_candidates" in names:
            reranks = [(a, r, e) for a, r, e in H.of("rerank_candidates") if not e and isinstance(r, dict)]
            stale = not reranks or set(reranks[-1][0].get("ids") or []) != set(elig)
            if stale and elig:
                return self._act(f"对 {len(elig)} 条合格候选做多信号精排 + MMR 多样性。",
                                 [("rerank_candidates", {"ids": elig, "top_n": min(len(elig), k + 4)})], step)
            if reranks:
                order = [x["id"] for x in reranks[-1][1].get("ranked", [])]
                ranked = [i for i in order if i in set(elig)] + [i for i in elig if i not in order]
                reasons = {x["id"]: x["reason"] for x in reranks[-1][1].get("ranked", [])}
            else:
                reasons = {}
        else:
            reasons = {}
        # 被评为 weak 的条目往后放
        ranked = [i for i in ranked if i not in weak] + [i for i in ranked if i in weak]
        # 8) 提交（若上次提交被工具拒绝，则剔除问题 id 再交）
        submits = H.of("submit_results")
        if submits and submits[-1][2]:
            msg = str(submits[-1][1])
            bad = set(re.findall(r"(v\d{6})", msg))
            ranked = [i for i in ranked if i not in bad]
        # 遵守 system prompt 的多样性规则：同一达人最多 2 条
        picked, per_creator = [], {}
        for i in ranked:
            h = pool[i]["creator"]
            if per_creator.get(h, 0) >= 2:
                continue
            per_creator[h] = per_creator.get(h, 0) + 1
            picked.append(i)
            if len(picked) == k:
                break
        items = []
        for i in picked:
            c = pool[i]
            why = reasons.get(i) or f"{c['format']}·match {c.get('match', 0):.2f}·广告分{c['ad_score']:.0f}"
            p = profiles.get(c["creator"])
            if p:
                why += f"·真实度{p['authenticity']:.2f}"
            items.append({"id": i, "reason": why})
        lang_zh = brief.get("language", "zh") == "zh"
        summary = (f"从 {len(pool)} 条候选中筛出 {len(items)} 条最适合投放的原生内容，已按需求匹配度、投放价值与达人多样性排序。"
                   if lang_zh else f"Shortlisted {len(items)} native creatives out of {len(pool)} candidates, ranked by brief fit, "
                                   f"ad value and creator diversity.")
        thought = ("根据评审意见替换被拒条目后重新提交。" if last_submit >= 0 and H.feedback else f"提交 Top {len(items)}。")
        return self._act(thought, [("submit_results", {"items": items, "summary": summary})], step)
