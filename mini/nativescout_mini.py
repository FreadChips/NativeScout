"""
NativeScout Mini —— 一个文件看懂完整版的核心思路（只用 Python 标准库，无需安装任何东西）

运行：
  python mini/nativescout_mini.py                 # 跑 3 个示例 + 小评测
  python mini/nativescout_mini.py "英国 帐篷 开箱"   # 跑你自己的需求

整个文件按「数据从哪来 → 怎么被找到 → Agent 怎么决策 → 怎么证明它有用」排列：
  ① 内容挖掘  mine()        原始帖子 → 低质过滤 → 去重 → 多模态打标签 → 安全快检 → 价值打分
  ② 检索      search()      关键词匹配 + 硬过滤（市场 / 粉丝量）
  ③ 工具      TOOLS         Agent 能调用的 3 个函数，统一走 call_tool()
  ④ Agent     run_agent()   意图理解 → 规划 → ReAct 循环 → 评审（不通过就打回）→ 输出
  ⑤ 评测      evaluate()    有标准答案的查询集，对比「有评审」和「去掉评审」

完整版里每一块都更复杂（见 mini/README.md 的对照表），但骨架就是这些。
"""
import math
import random
import re
import sys
from collections import Counter

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ═══════════════════════════════════════════════════════════════════
# 0. 业务词表：产品 / 内容形式 / 市场，各自带中英文同义词
# ═══════════════════════════════════════════════════════════════════
PRODUCTS = {
    "serum": ["serum", "精华"],
    "air_fryer": ["air fryer", "空气炸锅"],
    "tent": ["tent", "帐篷"],
    "headphones": ["headphones", "耳机"],
}
FORMATS = {
    "unboxing": ["unboxing", "开箱"],
    "review": ["review", "测评"],
    "tutorial": ["tutorial", "教程"],
}
REGIONS = {"US": ["us", "美国"], "UK": ["uk", "英国"], "JP": ["jp", "日本"]}

TEXT_RISK = ["giveaway scam", "miracle cure"]                 # 写在文案里 → 便宜的文本快检能抓到
VISUAL_RISK = ["beer bottle on table", "cigarette in frame"]  # 只出现在画面里 → 只有多模态深检能抓到


# ═══════════════════════════════════════════════════════════════════
# 模拟数据：900 条「经过多模态感知后的」短视频（caption = 文案，frames = 关键帧描述）
# truth 是隐藏真值，系统看不到，只给评测打标签用
# ═══════════════════════════════════════════════════════════════════
def make_raw_posts(n=900, seed=7):
    rng = random.Random(seed)
    creators = [dict(name=f"creator_{i:02d}", region=rng.choice(list(REGIONS)),
                     followers=rng.choice([5_000, 30_000, 120_000, 600_000]),
                     fav=rng.choice(list(PRODUCTS))) for i in range(24)]
    adjectives = ["honest", "quick", "first", "daily", "weekend", "budget", "real", "late night"]
    posts = []
    for i in range(n):
        if posts and rng.random() < 0.08:  # 8% 是搬运：别人的视频换个号重发
            src, c = rng.choice(posts), rng.choice(creators)
            posts.append({**src, "id": f"v{i:03d}", "creator": c["name"], "region": c["region"],
                          "followers": c["followers"], "caption": src["caption"] + " #repost #fyp"})
            continue
        c = rng.choice(creators)
        product = c["fav"] if rng.random() < 0.6 else rng.choice(list(PRODUCTS))  # 达人有偏好品类
        fmt = rng.choice(list(FORMATS))
        fmt_word = FORMATS[fmt][0] if rng.random() > 0.2 else "video"  # 20% 文案不提形式，只有画面能看出来
        caption = f"{rng.choice(adjectives)} {PRODUCTS[product][0]} {fmt_word} take {i}"
        frames = f"close-up of {PRODUCTS[product][0]}, {FORMATS[fmt][0]} scene"
        risk, r = None, rng.random()
        if r < 0.05:
            risk = rng.choice(TEXT_RISK); caption += f" {risk}"
        elif r < 0.15:
            risk = rng.choice(VISUAL_RISK); frames += f", {risk}"
        views = int(10 ** rng.uniform(2.3, 6.3))
        posts.append(dict(id=f"v{i:03d}", creator=c["name"], region=c["region"], followers=c["followers"],
                          duration=rng.randint(3, 60), views=views,
                          likes=int(views * rng.uniform(0.01, 0.12)), product_visible=rng.random() < 0.7,
                          caption=caption, frames=frames, truth=dict(product=product, format=fmt, risk=risk)))
    return posts


def mentions(text, word):
    """中文按子串匹配，英文按整词匹配（避免 'us' 命中 'business'）。"""
    if re.search(r"[一-鿿]", word):
        return word in text
    return re.search(rf"\b{re.escape(word)}\b", text) is not None


def find_key(table, text):
    return next((k for k, syns in table.items() if any(mentions(text, s) for s in syns)), None)


def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())


# ═══════════════════════════════════════════════════════════════════
# ① 内容挖掘：漏斗 —— 便宜的步骤在前处理全部，贵的步骤只处理幸存者
# ═══════════════════════════════════════════════════════════════════
def ad_score(p):
    """可解释的投放价值分：互动率 50 + 产品露出 30 + 播放量 20。完整版是带分项拆解的打分卡。"""
    er = p["likes"] / p["views"]
    return round(50 * min(er / 0.08, 1) + 30 * p["product_visible"] + 20 * min(math.log10(p["views"]) / 6, 1))


def mine(raw_posts):
    report, seen, library = Counter(), set(), []
    for p in raw_posts:
        if p["duration"] < 6 or p["views"] < 500:                       # 1. 低质过滤（规则，几乎零成本）
            report["1 低质过滤"] += 1; continue
        key = re.sub(r"#\w+", "", p["caption"]).strip()                # 2. 去重（完整版用 SimHash + LSH 抓近重复）
        if key in seen:
            report["2 搬运去重"] += 1; continue
        seen.add(key)
        doc = p["caption"] + " " + p["frames"]                         # 3. 多模态文档 = 文案 + 画面描述
        product, fmt = find_key(PRODUCTS, doc), find_key(FORMATS, doc)  #    打标签（完整版可切换成 LLM 抽取）
        if find_key(FORMATS, p["caption"]) is None:
            report["visual_only_format"] += 1
        if any(w in p["caption"] for w in TEXT_RISK):                   # 4. 品牌安全快检：只看文字，便宜但会漏
            report["4 安全快检拦截"] += 1; continue
        score = ad_score(p)
        if score < 35:                                                  # 5. 投放价值门槛
            report["5 投放价值不足"] += 1; continue
        library.append({**p, "product": product, "format": fmt, "ad_score": score,
                        "tokens": set(tokenize(doc + f" {product} {fmt}".replace("_", " ")))})
    report["= 入库素材"] = len(library)
    return library, report


# ═══════════════════════════════════════════════════════════════════
# ② 检索：硬过滤先筛（市场、粉丝量），再按关键词重合度 + 投放价值排序
#    完整版：手写 BM25 + 向量检索，用 RRF 融合两路名次
# ═══════════════════════════════════════════════════════════════════
LIBRARY, BY_ID = [], {}


def search(query, region=None, min_followers=0, exclude=(), k=20):
    q = set(tokenize(query))
    scored = []
    for c in LIBRARY:
        if c["id"] in exclude or (region and c["region"] != region) or c["followers"] < min_followers:
            continue
        overlap = len(q & c["tokens"])
        if overlap:
            scored.append((overlap + c["ad_score"] / 100, c))
    scored.sort(key=lambda x: -x[0])
    return [c for _, c in scored[:k]]


# ═══════════════════════════════════════════════════════════════════
# ③ 工具：Agent 能做的所有动作。设计要点写在注释里
# ═══════════════════════════════════════════════════════════════════
class Ctx:
    """一次搜索任务的工作集。候选的完整数据放在这里，LLM 只看到精简卡片 + id（指针模式），上下文不会膨胀。"""

    def __init__(self, exclude=()):
        self.pool = {}               # id -> 完整素材
        self.safety = {}             # id -> 深检结果
        self.exclude = set(exclude)  # 「模型看不到的约束」（如已展示过的）由工具层强制，不靠模型自觉
        self.submitted = None
        self.tool_calls = 0


def deep_check(c):
    """多模态品牌安全深检：文字 + 画面一起看。贵，所以只用在短名单上。"""
    return next((r for r in TEXT_RISK + VISUAL_RISK if r in c["caption"] + c["frames"]), "safe")


def tool_search(ctx, query, region=None, min_followers=0):
    hits = search(query, region, min_followers, exclude=ctx.exclude)
    for h in hits:
        ctx.pool[h["id"]] = h
    return [dict(id=h["id"], creator=h["creator"], product=h["product"], format=h["format"],
                 score=h["ad_score"]) for h in hits]  # 只回传卡片


def tool_check_safety(ctx, ids):
    for i in ids:
        ctx.safety[i] = deep_check(ctx.pool[i])
    return {i: ctx.safety[i] for i in ids}


def tool_submit(ctx, ids):
    unknown = [i for i in ids if i not in ctx.pool]
    if unknown:  # 防幻觉：只能提交本次真正检索到的 id
        raise ValueError(f"这些 id 本次没检索过：{unknown}")
    ctx.submitted = ids
    return {"accepted": len(ids)}


TOOLS = {"search_creatives": tool_search, "check_brand_safety": tool_check_safety, "submit_results": tool_submit}


def call_tool(ctx, name, args, log):
    """统一入口：计数、日志、异常 → 结构化错误（错误要回给模型让它自己修正，而不是让程序崩掉）。"""
    ctx.tool_calls += 1
    try:
        result = TOOLS[name](ctx, **args)
        if isinstance(result, list):
            brief = f"{len(result)} 条候选 {[r['id'] for r in result[:4]]}..."
        elif name == "check_brand_safety":
            brief = f"检查 {len(result)} 条，有问题的：{ {k: v for k, v in result.items() if v != 'safe'} }"
        else:
            brief = result
        shown = ", ".join(f"{k}={v!r}" if not (isinstance(v, list) and len(v) > 5) else f"{k}=[{len(v)} 个 id]"
                          for k, v in args.items() if v)
        log(f"      → {name}({shown}) 返回 {brief}")
        return {"ok": True, "result": result}
    except Exception as e:
        log(f"      → {name} 出错：{e}")
        return {"ok": False, "error": str(e)}


# ═══════════════════════════════════════════════════════════════════
# ④ Agent：意图理解 → 规划 → ReAct 循环 → 评审 ⟲
# ═══════════════════════════════════════════════════════════════════
class Session:
    """短期记忆：记住上一轮需求和已展示的结果，支持「再来几个」。"""

    def __init__(self):
        self.last_brief, self.shown = None, set()


def understand(query, session):
    """意图理解：自然语言 → 结构化需求单（brief）。
    真实系统里这是一次 LLM 调用 + JSON schema 结构化输出；这里用词表匹配代替。"""
    q = query.lower()
    if session.last_brief and any(w in q for w in ["再来", "换一批", "more"]):
        return dict(session.last_brief, refine=True)
    m = re.search(r"(\d+(?:\.\d+)?)\s*(万|w|k)", q)
    brief = dict(product=find_key(PRODUCTS, q),
                 formats=[f for f, syns in FORMATS.items() if any(mentions(q, s) for s in syns)],
                 region=find_key(REGIONS, q),
                 min_followers=int(float(m.group(1)) * (10_000 if m.group(2) in "万w" else 1_000)) if m else 0,
                 k=5)
    if not brief["product"]:
        brief["clarify"] = "你想推广什么产品？（比如精华、空气炸锅、帐篷、耳机）"
    return brief


def plan(brief):
    """规划：把需求拆成子查询，每种内容形式一路。完整版会先探测搜索空间大小再决定拆多细。"""
    base = PRODUCTS[brief["product"]][0]
    return [f"{base} {FORMATS[f][0]}" for f in brief["formats"]] or [base]


def policy(brief, ctx, feedback):
    """★ 这里就是 LLM 在 Agent 里的位置：输入「需求 + 已有工具结果 + 评审反馈」，输出「下一步调哪些工具」。

    真实系统：把这些信息拼成 prompt，让 Claude 返回 tool_use。
    这里用规则模拟一个「中等水平」的模型 —— 会检索、会排序，
    但第一次不会主动做深度安全检查，也不管同一个达人重复出现。这些疏漏要靠评审抓出来。"""
    filters = dict(region=brief["region"], min_followers=brief["min_followers"])
    if not ctx.pool:  # 还没检索：每个子查询一路，这几个调用互不依赖（完整版用 asyncio.gather 并行）
        return [("search_creatives", dict(query=q, **filters)) for q in plan(brief)]

    if feedback and "不安全" in feedback:  # 评审说有安全问题 → 这次学乖了，先把候选全部深检
        unchecked = [i for i in ctx.pool if i not in ctx.safety]
        if unchecked:
            return [("check_brand_safety", dict(ids=unchecked))]

    def relevance(c):
        return 100 * (c["product"] == brief["product"]) + 50 * (c["format"] in brief["formats"]) + c["ad_score"]

    picks, per_creator = [], Counter()
    for c in sorted(ctx.pool.values(), key=relevance, reverse=True):
        if c["product"] != brief["product"] or ctx.safety.get(c["id"], "safe") != "safe":
            continue  # 产品不对的宁可少给也不凑数
        if feedback and "同一达人过多" in feedback and per_creator[c["creator"]] >= 2:
            continue
        picks.append(c["id"]); per_creator[c["creator"]] += 1
        if len(picks) == brief["k"]:
            break
    return [("submit_results", dict(ids=picks))]


def react(brief, ctx, feedback, log, max_steps=6):
    """ReAct：想（policy 决定动作）→ 做（调工具）→ 看（结果进工作集）→ 再想 …… 直到提交。"""
    for step in range(1, max_steps + 1):
        actions = policy(brief, ctx, feedback)
        log(f"    第 {step} 步：调用 {', '.join(name for name, _ in actions)}")
        for name, args in actions:
            obs = call_tool(ctx, name, args, log)
            if name == "submit_results" and obs["ok"]:
                return ctx.submitted
    return list(ctx.pool)[:brief["k"]]  # 步数用完的兜底：保证总有输出


def critic(ids, ctx):
    """评审：能用代码判定的硬约束，绝不交给模型 —— 确定、可审计、零幻觉。
    完整版还有 LLM 软评审（这条内容到底贴不贴合需求），那是语义判断，才交给模型。"""
    problems = {}
    unsafe = [i for i in ids if deep_check(ctx.pool[i]) != "safe"]
    if unsafe:
        problems["不安全"] = unsafe
    over = [c for c, n in Counter(ctx.pool[i]["creator"] for i in ids).items() if n > 2]
    if over:
        problems["同一达人过多"] = over
    return problems


def run_agent(query, session=None, use_critic=True, verbose=True, max_rounds=3):
    log = print if verbose else (lambda *a: None)
    session = session or Session()
    log(f"\n需求：{query}")

    brief = understand(query, session)
    log(f"  ① 意图理解 → {brief}")
    if brief.get("clarify"):
        log(f"  需要澄清：{brief['clarify']}")
        return dict(brief=brief, ids=[], tool_calls=0)
    log(f"  ② 规划 → 子查询 {plan(brief)}")

    ctx = Ctx(exclude=session.shown if brief.get("refine") else ())
    feedback, ids = None, []
    for rnd in range(1, max_rounds + 1):
        log(f"  ③ ReAct 执行（第 {rnd} 轮）")
        ids = react(brief, ctx, feedback, log)
        if not use_critic:
            break
        feedback = critic(ids, ctx)
        log(f"  ④ 评审 → {'通过' if not feedback else f'打回：{feedback}'}")
        if not feedback:
            break
    if feedback and "不安全" in feedback:  # 打回次数用完仍有违规：最后一道防线直接剔除
        ids = [i for i in ids if i not in feedback["不安全"]]

    session.last_brief = {k: v for k, v in brief.items() if k != "refine"}
    session.shown |= set(ids)
    log(f"  ⑤ 结果（{len(ids)} 条，工具调用 {ctx.tool_calls} 次）：")
    for i in ids:
        c = BY_ID[i]
        log(f"     {i}  {c['creator']}  {c['product']}/{c['format']}  {c['region']}  "
            f"粉丝 {c['followers']:,}  价值分 {c['ad_score']}")
    return dict(brief=brief, ids=ids, tool_calls=ctx.tool_calls)


# ═══════════════════════════════════════════════════════════════════
# ⑤ 评测：每条查询有标准答案（来自隐藏真值），用同一套查询对比不同配置 —— 这就是消融实验
# ═══════════════════════════════════════════════════════════════════
EVAL_SET = [
    ("帮我找美国达人的空气炸锅测评视频", dict(product="air_fryer", formats=["review"], region="US")),
    ("UK tent unboxing", dict(product="tent", formats=["unboxing"], region="UK")),
    ("日本 耳机 教程，粉丝3万以上", dict(product="headphones", formats=["tutorial"], region="JP", min_followers=30_000)),
    ("serum review or tutorial in the US", dict(product="serum", formats=["review", "tutorial"], region="US")),
    ("英国 精华 视频", dict(product="serum", formats=[], region="UK")),
    ("美国 帐篷 开箱 粉丝1万以上", dict(product="tent", formats=["unboxing"], region="US", min_followers=10_000)),
    ("日本 空气炸锅", dict(product="air_fryer", formats=[], region="JP")),
    ("headphones review UK", dict(product="headphones", formats=["review"], region="UK")),
]


def is_relevant(c, gold):
    t = c["truth"]
    return (t["product"] == gold["product"] and (not gold["formats"] or t["format"] in gold["formats"])
            and c["region"] == gold["region"] and c["followers"] >= gold.get("min_followers", 0)
            and not t["risk"])


def evaluate():
    print(f"\n{'配置':<22}{'准确率@5':>10}{'违规率':>10}{'同达人超2条':>12}{'工具调用':>10}")
    for name, use_critic in [("完整版（有评审）", True), ("去掉评审", False)]:
        prec, viol, crowd, calls = [], [], [], []
        for query, gold in EVAL_SET:
            out = run_agent(query, use_critic=use_critic, verbose=False)
            items = [BY_ID[i] for i in out["ids"]]
            prec.append(sum(is_relevant(c, gold) for c in items) / out["brief"]["k"])
            viol.append(sum(bool(c["truth"]["risk"]) for c in items) / max(len(items), 1))
            crowd.append(any(n > 2 for n in Counter(c["creator"] for c in items).values()))
            calls.append(out["tool_calls"])
        avg = lambda xs: sum(xs) / len(xs)
        print(f"{name:<22}{avg(prec):>10.2f}{avg(viol):>10.1%}{avg(crowd):>12.0%}{avg(calls):>10.1f}")
    print("读法：去掉评审后，画面里的违规（只有深检看得到）和同达人扎堆都漏到了结果里；代价是多几次工具调用。")


# ═══════════════════════════════════════════════════════════════════
def build():
    global LIBRARY, BY_ID
    raw = make_raw_posts()
    LIBRARY, report = mine(raw)
    BY_ID = {c["id"]: c for c in LIBRARY}
    print(f"内容挖掘：{len(raw)} 条原始帖子")
    for step in ["1 低质过滤", "2 搬运去重", "4 安全快检拦截", "5 投放价值不足", "= 入库素材"]:
        print(f"  {step:<16}{report[step]:>5}")
    print(f"  （打标签时有 {report['visual_only_format']} 条的内容形式文案里没写，靠画面描述才识别出来）")


def main():
    build()
    if len(sys.argv) > 1:
        run_agent(" ".join(sys.argv[1:]))
        return
    print("\n════ 示例 1：完整流程（注意第 1 轮被评审打回）════")
    session = Session()
    run_agent("帮我找美国达人的空气炸锅测评视频，粉丝1万以上", session)
    print("\n════ 示例 2：追问 —— 会话记忆会排除已展示的结果 ════")
    run_agent("再来几个", session)
    print("\n════ 示例 3：信息不足 → 追问而不是瞎猜 ════")
    run_agent("帮我找点好视频")
    print("\n════ 评测：同一批查询，对比有无评审 ════")
    evaluate()


if __name__ == "__main__":
    main()
