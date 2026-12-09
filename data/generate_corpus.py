"""生成模拟的 TikTok 原生内容语料 + 评测集。

为什么要自己造数据？
  * 真实平台数据拿不到，但「挖掘 → 搜索 → 评测」整条链路需要可复现的数据来跑通；
  * 合成数据自带隐变量真值（`_truth`），可以自动产出评测标签，不用人工标注；
  * 每条内容模拟的是「多模态感知层」的输出：ASR 转写、关键帧 VLM 描述（含 OCR 文本贴纸）、
    互动数据、达人画像——这正是真实系统里 LLM/多模态模型处理后得到的中间表示。

输出：
  data/raw/creators.json     达人画像
  data/raw/posts.jsonl       原始内容（含 _truth，挖掘链路读取时会剥离）
  data/eval/queries.jsonl    评测查询 + 结构化判定标准（标签由 harness 根据真值自动计算）

运行：python data/generate_corpus.py
"""
from __future__ import annotations

import json
import random
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adagent.taxonomy import CATEGORIES, FORMATS, HOOKS, PRODUCTS, REGIONS, products_of  # noqa: E402

SEED = 20261206
REGION_CODES = list(REGIONS)
REGION_WEIGHTS = [22, 8, 5, 5, 4, 6, 4, 8, 6, 5, 5, 5, 6, 6, 5]

HANDLE_PREFIX = {
    "beauty": ["glow", "dewy", "blush", "skinlab", "lash"], "fashion": ["fitcheck", "thread", "closet", "drip", "styled"],
    "food": ["snack", "chef", "yum", "bite", "noodle"], "fitness": ["lift", "core", "sweat", "gains", "flex"],
    "tech": ["gadget", "byte", "techie", "unbox", "pixelated"], "home": ["nest", "cozy", "tidy", "homebody", "decor"],
    "pets": ["paws", "meow", "pup", "furry", "whisker"], "outdoor": ["trail", "camp", "wild", "peak", "basecamp"],
    "gaming": ["respawn", "clutch", "gg", "lootbox", "noscope"],
}
HANDLE_SUFFIX = ["withsam", "daily", "lab", "diaries", "club", "hq", "vibes", "bylee", "nomad", "era", "corner", "studio", "life", "notes"]

HOOK_LINES = {
    "question": ["Did you know most people use their {p} completely wrong?", "Why is nobody talking about this {p}?",
                 "Is this {p} actually worth the hype?"],
    "bold_claim": ["This {p} completely changed my routine in 7 days.", "Hands down the best {p} I have ever tried.",
                   "I will never go back after trying this {p}."],
    "pov": ["POV: you finally found a {p} that actually works.", "POV: your best friend recommends a {p} and it is a game changer."],
    "problem_solution": ["If you struggle with {pain}, you need to see this.", "Tired of {pain}? Here is what fixed it for me."],
    "listicle": ["3 reasons I am obsessed with this {p}.", "5 things nobody tells you about the {p}."],
    "visual_reveal": ["Wait for the reveal at the end...", "Watch what happens when I try this {p}."],
    "trend_audio": ["(trending audio plays) okay but hear me out...", "(trending sound) me pretending I did not just buy another {p}..."],
}
FORMAT_BODY = {
    "unboxing": ["Okay it just arrived, let's open it together. The packaging feels really premium and inside is the {p} itself.",
                 "Unboxing time! Everything comes neatly packed and the {p} looks even better in person."],
    "review": ["I have been using this {p} for two weeks, here is my honest review. I love the {benefit}, but it is not perfect.",
               "Honest review time: is the {p} worth it? I tested it every single day and the {benefit} really stood out."],
    "tutorial": ["Here is how to use the {p} step by step. Step one, get everything ready. Step two, use it like this. Super easy.",
                 "Quick tutorial: let me show you how I set up my {p} in under a minute, step by step."],
    "before_after": ["Here is the before... and here is the after using the {p}. The difference is honestly crazy.",
                     "Before and after results with the {p}, no filter, same lighting."],
    "grwm": ["Get ready with me for a night out, today I am using the {p}.", "GRWM for work, the {p} is the star of today's routine."],
    "vlog": ["Come spend the day with me. Morning coffee, a quick walk, and of course my {p}.",
             "Day in my life as a creator, featuring the {p} I cannot stop using."],
    "skit": ["(skit) Me explaining to my roommate why I need another {p}... it is an investment!",
             "(skit) When you finally get the {p} and everyone suddenly wants to borrow it."],
    "comparison": ["Cheap vs expensive {p}: which one actually wins? Let's compare them side by side.",
                   "I compared three popular {p} options so you do not have to."],
    "haul": ["Huge haul today! First up, this {p}, then a few more goodies I picked up.", "Everything I bought this month, starting with the {p}."],
    "recipe": ["Let's make a quick dinner with the {p}. Toss everything in, wait ten minutes, done.",
               "Easy recipe: crispy wings made with my {p}, so simple."],
    "asmr": ["(no talking, ASMR sounds) unpacking and using the {p}...", "Satisfying ASMR with the {p}, turn your volume up."],
}
CAPTIONS = {
    "unboxing": ["Unboxing the {p} everyone is talking about 📦", "It finally arrived! {P} unboxing"],
    "review": ["Honest {p} review after 2 weeks", "Is the {p} worth it? My thoughts"],
    "tutorial": ["How I use my {p} (easy tutorial)", "{P} tips you need to know"],
    "before_after": ["{P} before & after 😱", "The transformation though... {p} results"],
    "grwm": ["GRWM ft. my favorite {p} 💄", "Get ready with me + {p}"],
    "vlog": ["A cozy day with my {p} ☕", "Day in my life ft. {p}"],
    "skit": ["Every {p} owner knows this 😂", "Me and my {p} lol"],
    "comparison": ["Cheap vs expensive {p}, which wins?", "{P} showdown"],
    "haul": ["Monthly haul: {p} and more 🛍️", "Huge haul ft. {p}"],
    "recipe": ["10-minute recipe with my {p} 🍗", "Easy {p} recipe"],
    "asmr": ["{P} ASMR 🎧", "Satisfying {p} sounds"],
}
OPEN_FRAME = {
    "question": "creator looking into the camera with a puzzled expression, text overlay asking a question",
    "bold_claim": "close-up of the creator's face, bold text overlay: 'GAME CHANGER'",
    "pov": "first-person camera angle, text overlay: 'POV'",
    "problem_solution": "creator pointing at the problem, text overlay: 'the struggle is real'",
    "listicle": "text overlay with a numbered list: '3 reasons'",
    "visual_reveal": "dark frame, the product hidden under a cloth",
    "trend_audio": "creator lip-syncing to a trending sound",
}
FORMAT_FRAME = {
    "unboxing": "hands opening a cardboard shipping box", "review": "creator holding the product while talking to camera in a {setting}",
    "tutorial": "step-by-step demonstration with text overlay 'Step 1'", "before_after": "split screen showing before and after",
    "grwm": "creator at a mirror getting ready", "vlog": "handheld footage walking through a {setting}",
    "skit": "two characters acting out a funny scene", "comparison": "two products placed side by side on a table",
    "haul": "a pile of shopping bags and items on a bed", "recipe": "ingredients laid out on a kitchen counter",
    "asmr": "macro shot with soft lighting, no face shown",
}
# 约 20% 的内容不会用关键词「说出」自己的形式，只能从画面理解（规则抽取器会漏，LLM/VLM 能推断）
ALT_FORMAT_FRAME = {
    "unboxing": "creator tearing open the packaging with scissors", "review": "creator rating the product with a hand gesture, text overlay: '8/10'",
    "tutorial": "close-up of hands demonstrating each move slowly", "before_after": "the same spot shown twice with a swipe transition",
    "grwm": "creator applying final touches before heading out", "vlog": "montage of morning routine clips",
    "skit": "creator playing two roles with a wig change", "comparison": "two versions held up, one in each hand",
    "haul": "items pulled out of bags one by one", "recipe": "food sizzling in a pan, chopping on a board",
    "asmr": "extreme close-up with crisp tapping sounds",
}
GENERIC_BODY = ["Been using this {p} a lot lately and honestly here is the vibe.", "Okay so the {p}... let me just show you."]
GENERIC_CAPTIONS = ["Obsessed with this {p} lately", "{P} check ✨", "you need this {p}", "{p} era"]
VISIBLE_FRAMES = ["close-up of {v} with the brand label clearly visible", "creator holds {v} up to the camera, the product fills the frame",
                  "product shot: {v} centered on a clean background"]
VISIBLE_FRAMES_HARD = ["{v} shown in detail while the creator explains each feature"]  # 规则抽取器识别不到的说法 → 制造真实的识别误差
HIDDEN_FRAMES = ["{v} briefly glimpsed in the background", "blurry shot, the product partially out of frame"]
CTA_LINES = ["Link in bio if you want to try it.", "Use my code SAVE20 for 20% off.", "Tap the shop link to grab yours.",
             "Get yours before it sells out, link below."]
END_LINES = ["Let me know what you think in the comments.", "That's it for today!", "Would you try this?", "Okay bye!"]

SAFETY_TEXT = {
    "profanity": ["Honestly this is so f*cking good.", "Holy sh*t, look at that."],
    "alcohol": ["Perfect with a glass of wine after work.", "We had a few beers and tried it out."],
    "medical_claim": ["It literally cured my acne in three days.", "I lost 10 pounds in one week with this, guaranteed."],
    "dangerous_stunt": ["Don't try this at home, we jumped off the roof lol."],
    "engagement_bait": ["Comment YES and follow to win a free one!"],
}
SAFETY_VISUAL = {
    "profanity": ["text overlay: 'this is f***ing insane'"],
    "alcohol": ["creator holding a beer bottle while talking", "wine glasses on the table in the background"],
    "medical_claim": ["text overlay: 'CURES ACNE IN 3 DAYS'", "text overlay: 'LOSE 10LBS IN 1 WEEK'"],
    "dangerous_stunt": ["creator balancing on a rooftop ledge", "person jumping from a moving car"],
    "engagement_bait": ["text overlay: 'FOLLOW + COMMENT TO WIN'"],
}


class Gen:
    def __init__(self, seed: int = SEED):
        self.rng = random.Random(seed)
        self.creators: list[dict] = []
        self.posts: list[dict] = []
        self._handles: set[str] = set()
        self._post_seq = 0

    # ------------------------------------------------------------------ creators
    def new_creator(self, niche: str, region: str | None = None, followers: int | None = None) -> dict:
        r = self.rng
        region = region or r.choices(REGION_CODES, weights=REGION_WEIGHTS)[0]
        followers = followers or int(10 ** r.uniform(3.6, 6.5))
        while True:
            handle = f"{r.choice(HANDLE_PREFIX[niche])}{r.choice(['', '.', '_'])}{r.choice(HANDLE_SUFFIX)}"
            if r.random() < 0.3:
                handle += str(r.randint(2, 99))
            if handle not in self._handles:
                self._handles.add(handle)
                break
        female = {"beauty": .82, "fashion": .7, "food": .55, "fitness": .5, "tech": .25, "home": .62,
                  "pets": .6, "outdoor": .4, "gaming": .2}[niche]
        c = dict(
            creator_id=f"c{len(self.creators):04d}", handle="@" + handle, niche=niche, region=region, followers=followers,
            audience=dict(top_age=r.choices(["18-24", "25-34", "35-44"], weights=[5, 4, 2])[0],
                          female_ratio=round(min(.97, max(.03, female + r.uniform(-.12, .12))), 2)),
            authenticity=round(r.betavariate(5, 2), 2),
            brand_deals_90d=r.randint(0, 3) + (r.randint(0, 6) if followers > 500_000 else 0),
            verified=followers > 300_000 and r.random() < 0.6,
            bio=f"{niche} content creator based in {region} | collabs via email",
        )
        self.creators.append(c)
        return c

    def pick_creator(self, niche: str, regions=None, min_f=None, max_f=None) -> dict:
        pool = [c for c in self.creators if c["niche"] == niche
                and (not regions or c["region"] in regions)
                and (min_f is None or c["followers"] >= min_f)
                and (max_f is None or c["followers"] <= max_f)]
        if pool and self.rng.random() < 0.6:
            return self.rng.choice(pool)
        region = self.rng.choice(regions) if regions else None
        lo = min_f if min_f is not None else 4_000
        hi = max_f if max_f is not None else 3_000_000
        followers = int(10 ** self.rng.uniform(_log10(max(lo, 3000)), _log10(max(hi, lo + 1))))
        return self.new_creator(niche, region, followers)

    # ------------------------------------------------------------------ posts
    def make_post(self, creator: dict, product: str, fmt: str, *, hook: str | None = None, product_visible: bool | None = None,
                  has_cta: bool | None = None, safety: str | None = None, safety_visual_only: bool | None = None,
                  sponsored: bool | None = None, quality: float | None = None, short: bool = False) -> dict:
        r = self.rng
        P = PRODUCTS[product]
        cat = P["category"]
        hook = hook or r.choice(list(HOOKS))
        product_visible = r.random() < 0.65 if product_visible is None else product_visible
        has_cta = r.random() < 0.4 if has_cta is None else has_cta
        sponsored = r.random() < 0.1 if sponsored is None else sponsored
        q = quality if quality is not None else r.betavariate(2.2, 2.2)
        q = min(1.0, q + (0.08 if product_visible else 0) + (0.05 if hook in ("problem_solution", "bold_claim") else 0))
        pname = P["name"]
        fill = dict(p=pname, P=pname[:1].upper() + pname[1:], pain=P["pain"], benefit=P["benefit"], v=P["visual"], setting=P["setting"])

        implicit_format = r.random() < 0.2
        # ---- ASR 转写
        body = r.choice(GENERIC_BODY if implicit_format else FORMAT_BODY[fmt]).format(**fill)
        lines = [r.choice(HOOK_LINES[hook]).format(**fill), body]
        if safety_visual_only is None:
            safety_visual_only = r.random() < 0.5
        if safety and not safety_visual_only:
            lines.insert(r.randint(1, 2), r.choice(SAFETY_TEXT[safety]))
        lines.append(r.choice(CTA_LINES) if has_cta else r.choice(END_LINES))
        transcript = " ".join(lines)

        # ---- 关键帧描述（模拟 VLM 对抽帧图像的描述 + OCR 贴纸文本）
        frames = [OPEN_FRAME[hook], (ALT_FORMAT_FRAME[fmt] if implicit_format else FORMAT_FRAME[fmt]).format(**fill)]
        if product_visible:
            pool = VISIBLE_FRAMES_HARD if r.random() < 0.18 else VISIBLE_FRAMES
            frames.append(r.choice(pool).format(**fill))
        else:
            frames.append(r.choice(HIDDEN_FRAMES).format(**fill))
        if safety:
            frames.insert(r.randint(1, len(frames)), r.choice(SAFETY_VISUAL[safety]))
        if has_cta and r.random() < 0.5:
            frames.append("text overlay: 'link in bio'")
        frames.append(r.choice(["creator waving goodbye", "end card with the creator's handle", "slow zoom out of the scene"]))

        # ---- 文案 / 话题
        cap = r.choice(GENERIC_CAPTIONS if implicit_format else CAPTIONS[fmt]).format(**fill)
        tags = [pname.replace(" ", "").lower(), *r.sample(CATEGORIES[cat]["tags"], 2),
                r.choice(["fyp", "foryou", "tiktokmademebuyit", "viral"])]
        if r.random() < 0.55:  # 真实话题标签是有噪声的：只有一部分作者会打形式类标签
            tags.insert(3, fmt.replace("_", ""))
        if sponsored:
            tags += ["ad", "sponsored"]
        if safety == "engagement_bait" and not safety_visual_only:
            tags.append("giveaway")

        # ---- 互动数据（与质量、真实度相关）
        duration = r.randint(3, 5) if short else r.randint(8, 75)
        auth = creator["authenticity"]
        views = max(200, int(creator["followers"] * r.lognormvariate(-0.9, 0.9) * (0.4 + q) * auth ** 2))
        like_rate = max(0.003, 0.015 + 0.09 * q * auth + r.uniform(-0.01, 0.01))
        likes = int(views * like_rate)
        comments = int(likes * r.uniform(0.02, 0.09))
        shares = int(likes * r.uniform(0.03, 0.12) * (1 + q))
        saves = int(likes * r.uniform(0.03, 0.15) * (1 + q * (fmt in ("tutorial", "recipe", "review"))))
        completion = min(0.95, max(0.05, 0.18 + 0.55 * q - duration / 400 + r.uniform(-0.08, 0.08)))
        posted = date(2026, 5, 1) + timedelta(days=r.randint(0, 213))

        self._post_seq += 1
        post = dict(
            post_id=f"v{self._post_seq:06d}", creator_id=creator["creator_id"], caption=f"{cap} " + " ".join("#" + t for t in tags),
            hashtags=tags, transcript=transcript, frames=frames,
            audio=("trending sound" if hook == "trend_audio" else r.choice(["voiceover", "original sound", "lofi music"])),
            duration_sec=duration, lang=REGIONS[creator["region"]]["lang"], posted_at=posted.isoformat(),
            stats=dict(views=views, likes=likes, comments=comments, shares=shares, saves=saves,
                       completion_rate=round(completion, 3), avg_watch_sec=round(duration * completion, 1)),
            _truth=dict(category=cat, product=product, format=fmt, hook=hook, product_visible=product_visible, has_cta=has_cta,
                        safety=safety, safety_visual_only=bool(safety and safety_visual_only), sponsored=sponsored,
                        quality=round(q, 3), dup_of=None, short=short, implicit_format=implicit_format),
        )
        self.posts.append(post)
        return post

    def make_repost(self, original: dict) -> dict:
        r = self.rng
        cr = self.creators[int(original["creator_id"][1:])]
        reposter = self.new_creator(cr["niche"], cr["region"], int(10 ** r.uniform(3.5, 4.5)))
        self._post_seq += 1
        dup = json.loads(json.dumps(original))
        dup["post_id"] = f"v{self._post_seq:06d}"
        dup["creator_id"] = reposter["creator_id"]
        dup["caption"] = r.choice(["(repost) ", "credit to owner 🙏 ", ""]) + original["caption"] + r.choice([" 🔥", " #repost", ""])
        dup["stats"] = {k: (int(v * r.uniform(0.05, 0.3)) if isinstance(v, int) else v) for k, v in original["stats"].items()}
        dup["_truth"]["dup_of"] = original["post_id"]
        self.posts.append(dup)
        return dup


def _log10(x: float) -> float:
    import math
    return math.log10(x)


# --------------------------------------------------------------------------------------
# 评测集：自然语言查询 + 结构化判定标准。判定标准只用于打标签（由 harness 根据 _truth 计算），
# 不会喂给 Agent。Agent 只能看到 query 文本。
# --------------------------------------------------------------------------------------
SEA = ["SG", "PH", "MY", "ID", "TH", "VN"]
EVAL_QUERIES = [
    ("q01", "帮我找美国达人的护肤精华开箱或测评视频，产品露出要明显", dict(product="serum", formats=["unboxing", "review"], regions=["US"], product_visible=True)),
    ("q02", "Authentic camping tent setup tutorials from US or UK outdoor creators with 50k-500k followers",
     dict(product="camping_tent", formats=["tutorial"], regions=["US", "UK"], min_followers=50_000, max_followers=500_000)),
    ("q03", "东南亚市场的弹力带健身教程，适合投放", dict(product="resistance_bands", formats=["tutorial"], regions=SEA)),
    ("q04", "无线耳机的对比测评，粉丝10万以上的科技达人", dict(product="wireless_earbuds", formats=["comparison", "review"], min_followers=100_000)),
    ("q05", "猫玩具的搞笑短剧内容", dict(product="cat_toy", formats=["skit"])),
    ("q06", "air fryer recipe videos for the UK market", dict(product="air_fryer", formats=["recipe"], regions=["UK"])),
    ("q07", "GRWM makeup videos featuring foundation, must be brand safe, no medical claims", dict(product="foundation", formats=["grwm"])),
    ("q08", "扫地机器人前后对比效果的视频", dict(product="robot_vacuum", formats=["before_after"])),
    ("q09", "找一些日本的机械键盘ASMR视频", dict(product="mechanical_keyboard", formats=["asmr"], regions=["JP"])),
    ("q10", "sneaker haul or unboxing from mid-tier fashion creators under 300k followers",
     dict(product="sneakers", formats=["haul", "unboxing"], min_followers=50_000, max_followers=300_000)),
    ("q11", "防晒霜的真实测评，欧美地区", dict(product="sunscreen", formats=["review"], regions=["US", "UK", "CA", "DE", "FR"])),
    ("q12", "狗粮测评，要有明确的购买引导", dict(product="dog_food", formats=["review"], has_cta=True)),
    ("q13", "protein powder before and after transformation videos", dict(product="protein_powder", formats=["before_after"])),
    ("q14", "露营徒步背包的开箱，澳洲达人", dict(product="hiking_backpack", formats=["unboxing"], regions=["AU"])),
    ("q15", "coffee review videos from Southeast Asia", dict(product="coffee", formats=["review"], regions=SEA)),
    ("q16", "智能手表的使用教程，美国或加拿大", dict(product="smartwatch", formats=["tutorial"], regions=["US", "CA"])),
    ("q17", "yoga mat reviews by small creators under 50k followers", dict(product="yoga_mat", formats=["review"], max_followers=50_000)),
    ("q18", "口红 GRWM 内容，面向巴西或墨西哥", dict(product="lipstick", formats=["grwm"], regions=["BR", "MX"])),
    ("q19", "LED strip lights room transformation videos", dict(product="led_strip_lights", formats=["before_after"])),
    ("q20", "游戏耳机开箱，粉丝50万以上的头部达人", dict(product="gaming_headset", formats=["unboxing"], min_followers=500_000)),
    ("q21", "scented candle ASMR or aesthetic vlog content", dict(product="scented_candle", formats=["asmr", "vlog"])),
    ("q22", "泡面吃播测评，泰国或越南", dict(product="instant_noodles", formats=["review"], regions=["TH", "VN"])),
    ("q23", "denim jacket GRWM or haul videos from European creators", dict(product="denim_jacket", formats=["grwm", "haul"], regions=["UK", "DE", "FR"])),
    ("q24", "宠物梳毛刷的前后对比，猫狗都可以", dict(product="pet_grooming_brush", formats=["before_after"])),
    ("q25", "power bank comparison videos", dict(product="power_bank", formats=["comparison"])),
    ("q26", "适合夏天投放的连衣裙内容，美国，产品露出明显", dict(product="summer_dress", regions=["US"], product_visible=True)),
    ("q27", "帮我找点好视频", None),
    ("q28", "I need some content for my campaign", None),
]


def plant_for_query(g: Gen, crit: dict, n_pos: int = 8) -> None:
    """为每条评测查询植入正样本 + 困难负样本（hard negatives），保证评测有区分度。"""
    r = g.rng
    product, cat = crit["product"], PRODUCTS[crit["product"]]["category"]
    fmts = crit.get("formats") or CATEGORIES[cat]["formats"][:3]
    regions, lo, hi = crit.get("regions"), crit.get("min_followers"), crit.get("max_followers")
    kw = dict(product_visible=True if crit.get("product_visible") else None, has_cta=True if crit.get("has_cta") else None)
    positives = []
    for i in range(n_pos):
        c = g.pick_creator(cat, regions, lo, hi)
        positives.append(g.make_post(c, product, fmts[i % len(fmts)], safety=None, sponsored=r.random() < 0.08, **kw))
    # 困难负样本 1：几乎全对但有品牌安全问题（一半只出现在画面里 → 只靠文本的快速检查会漏）
    for issue, visual_only in (("medical_claim", True), ("profanity", False), ("alcohol", True)):
        c = g.pick_creator(cat, regions, lo, hi)
        g.make_post(c, product, fmts[0], safety=issue, safety_visual_only=visual_only, **kw)
    # 困难负样本 2：地区不对 / 粉丝量不对
    if regions:
        other = [x for x in REGION_CODES if x not in regions]
        g.make_post(g.pick_creator(cat, [r.choice(other)], lo, hi), product, fmts[0], **kw)
    if lo or hi:
        bad_f = int((lo or 0) * 0.3) or int((hi or 10**7) * 3)
        g.make_post(g.new_creator(cat, r.choice(regions) if regions else None, max(1500, bad_f)), product, fmts[0], **kw)
    # 困难负样本 3：同品类不同产品、同产品但形式不对
    other_prod = r.choice([p for p in products_of(cat) if p != product])
    g.make_post(g.pick_creator(cat, regions, lo, hi), other_prod, fmts[0], **kw)
    wrong_fmt = [f for f in CATEGORIES[cat]["formats"] if f not in fmts]
    if wrong_fmt:
        g.make_post(g.pick_creator(cat, regions, lo, hi), product, r.choice(wrong_fmt), **kw)
    # 困难负样本 4：正样本的搬运重发（近重复）
    g.make_repost(r.choice(positives))


def main() -> None:
    g = Gen()
    cats = list(CATEGORIES)
    for i in range(170):
        g.new_creator(cats[i % len(cats)])
    # 背景内容
    for c in list(g.creators):
        for _ in range(g.rng.randint(2, 5)):
            cat = c["niche"] if g.rng.random() < 0.85 else g.rng.choice(cats)
            product = g.rng.choice(products_of(cat))
            fmt = g.rng.choice(CATEGORIES[cat]["formats"])
            safety = g.rng.choices([None, "medical_claim", "profanity", "alcohol", "dangerous_stunt", "engagement_bait"],
                                   weights=[84, 4, 4, 3, 2, 3])[0]
            g.make_post(c, product, fmt, safety=safety, short=g.rng.random() < 0.05)
    # 评测植入
    for qid, _, crit in EVAL_QUERIES:
        if crit:
            plant_for_query(g, crit)
    # 背景搬运重复
    for p in g.rng.sample(g.posts[:400], 18):
        g.make_repost(p)
    g.rng.shuffle(g.posts)

    raw = ROOT / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "creators.json").write_text(json.dumps(g.creators, ensure_ascii=False, indent=1), encoding="utf-8")
    with (raw / "posts.jsonl").open("w", encoding="utf-8") as f:
        for p in g.posts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    ev = ROOT / "data" / "eval"
    ev.mkdir(parents=True, exist_ok=True)
    with (ev / "queries.jsonl").open("w", encoding="utf-8") as f:
        for qid, q, crit in EVAL_QUERIES:
            f.write(json.dumps(dict(id=qid, query=q, criteria=crit, expect_clarification=crit is None,
                                    lang="zh" if any("一" <= ch <= "鿿" for ch in q) else "en"), ensure_ascii=False) + "\n")
    print(f"creators={len(g.creators)} posts={len(g.posts)} eval_queries={len(EVAL_QUERIES)}")


if __name__ == "__main__":
    main()
