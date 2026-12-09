"""共享业务分类体系（Taxonomy）。

语料生成器、内容挖掘链路、Mock LLM 的意图解析都依赖这里，保证三方对
「品类 / 产品 / 内容形式 / 钩子类型 / 地区 / 品牌安全」的定义一致。

真实系统里这一层通常是：运营维护的标签体系 + 同义词表 + LLM 做开放域归一化。
接入真实 LLM 时，这些枚举值会被写进 Prompt / JSON Schema，约束模型输出到合法取值。
"""
from __future__ import annotations

# --------------------------------------------------------------------------------------
# 产品（每个产品挂在一个品类下）。en/zh 为同义词，用于查询理解与内容识别。
# --------------------------------------------------------------------------------------
PRODUCTS: dict[str, dict] = {
    # ---- beauty ----
    "serum": dict(category="beauty", name="serum", en=["vitamin c serum", "face serum", "serum"], zh=["精华液", "精华"],
                  benefit="glowing skin", pain="dull, uneven skin", visual="a glass dropper bottle", setting="bathroom vanity"),
    "sunscreen": dict(category="beauty", name="sunscreen", en=["sunscreen", "sunblock", "spf"], zh=["防晒霜", "防晒"],
                      benefit="no white cast", pain="greasy sunscreen", visual="a white sunscreen tube", setting="sunny balcony"),
    "lipstick": dict(category="beauty", name="lipstick", en=["lipstick", "lip tint", "lip color"], zh=["口红", "唇膏", "唇釉"],
                     benefit="long-lasting color", pain="lipstick that fades by noon", visual="a gold lipstick bullet", setting="vanity mirror"),
    "foundation": dict(category="beauty", name="foundation", en=["foundation", "base makeup"], zh=["粉底液", "粉底"],
                       benefit="a flawless base", pain="cakey foundation", visual="a frosted foundation bottle", setting="vanity mirror"),
    # ---- fashion ----
    "sneakers": dict(category="fashion", name="sneakers", en=["sneakers", "sneaker", "trainers", "shoes"], zh=["运动鞋", "球鞋", "鞋子"],
                     benefit="all-day comfort", pain="shoes that hurt after an hour", visual="a pair of white sneakers", setting="city street"),
    "denim_jacket": dict(category="fashion", name="denim jacket", en=["denim jacket", "jean jacket"], zh=["牛仔外套", "牛仔夹克"],
                         benefit="effortless layering", pain="outfits that feel boring", visual="a light-wash denim jacket", setting="bedroom closet"),
    "summer_dress": dict(category="fashion", name="summer dress", en=["summer dress", "sundress", "dress"], zh=["连衣裙", "裙子"],
                         benefit="breezy summer looks", pain="clothes that are too hot for summer", visual="a floral summer dress", setting="beach boardwalk"),
    "handbag": dict(category="fashion", name="handbag", en=["handbag", "tote bag", "purse"], zh=["手提包", "包包"],
                    benefit="fits everything", pain="bags that never fit your laptop", visual="a structured leather handbag", setting="cafe"),
    # ---- food ----
    "instant_noodles": dict(category="food", name="instant noodles", en=["instant noodles", "ramen", "noodles"], zh=["方便面", "泡面", "速食面"],
                            benefit="a 5-minute meal", pain="no time to cook", visual="a steaming bowl of spicy noodles", setting="dorm kitchen"),
    "coffee": dict(category="food", name="coffee", en=["coffee", "cold brew", "latte"], zh=["咖啡"],
                   benefit="cafe-quality coffee at home", pain="expensive cafe runs", visual="an iced latte in a glass", setting="home kitchen"),
    "protein_bar": dict(category="food", name="protein bar", en=["protein bar", "snack bar"], zh=["蛋白棒"],
                        benefit="a healthy snack on the go", pain="sugary snacks", visual="a chocolate protein bar", setting="office desk"),
    "air_fryer": dict(category="food", name="air fryer", en=["air fryer", "airfryer"], zh=["空气炸锅"],
                      benefit="crispy food with no oil", pain="greasy deep-fried food", visual="a black air fryer basket", setting="home kitchen"),
    # ---- fitness ----
    "resistance_bands": dict(category="fitness", name="resistance bands", en=["resistance bands", "resistance band", "workout bands"], zh=["弹力带", "阻力带"],
                             benefit="a full-body home workout", pain="no time for the gym", visual="a set of colorful resistance bands", setting="living room"),
    "yoga_mat": dict(category="fitness", name="yoga mat", en=["yoga mat", "exercise mat"], zh=["瑜伽垫"],
                     benefit="a non-slip grip", pain="a mat that slides around", visual="a purple yoga mat", setting="bright studio"),
    "protein_powder": dict(category="fitness", name="protein powder", en=["protein powder", "whey protein", "protein shake"], zh=["蛋白粉"],
                           benefit="faster recovery", pain="being sore for days", visual="a large tub of protein powder", setting="home gym"),
    # ---- tech ----
    "wireless_earbuds": dict(category="tech", name="wireless earbuds", en=["wireless earbuds", "earbuds", "earphones"], zh=["无线耳机", "蓝牙耳机", "耳机"],
                             benefit="crystal clear sound", pain="earbuds that keep falling out", visual="a white earbuds charging case", setting="desk setup"),
    "smartwatch": dict(category="tech", name="smartwatch", en=["smartwatch", "smart watch", "fitness tracker"], zh=["智能手表", "手表"],
                       benefit="tracking everything on your wrist", pain="missing important notifications", visual="a smartwatch on a wrist", setting="desk setup"),
    "power_bank": dict(category="tech", name="power bank", en=["power bank", "portable charger", "battery pack"], zh=["充电宝", "移动电源"],
                       benefit="never running out of battery", pain="your phone dying at 2pm", visual="a slim magnetic power bank", setting="train station"),
    "mechanical_keyboard": dict(category="tech", name="mechanical keyboard", en=["mechanical keyboard", "keyboard"], zh=["机械键盘", "键盘"],
                                benefit="the most satisfying typing feel", pain="a mushy laptop keyboard", visual="a pastel mechanical keyboard", setting="desk setup"),
    # ---- home ----
    "robot_vacuum": dict(category="home", name="robot vacuum", en=["robot vacuum", "robovac", "vacuum"], zh=["扫地机器人", "扫地机"],
                         benefit="floors that clean themselves", pain="pet hair everywhere", visual="a round robot vacuum", setting="living room"),
    "led_strip_lights": dict(category="home", name="LED strip lights", en=["led strip lights", "led lights", "strip lights"], zh=["LED灯带", "灯带", "氛围灯"],
                             benefit="instant room ambience", pain="a boring dark bedroom", visual="glowing purple LED strips", setting="bedroom"),
    "scented_candle": dict(category="home", name="scented candle", en=["scented candle", "candle"], zh=["香薰蜡烛", "蜡烛", "香薰"],
                           benefit="a cozy, relaxing home", pain="a room that smells stale", visual="a lit candle in an amber jar", setting="cozy bedroom"),
    "storage_organizer": dict(category="home", name="storage organizer", en=["storage organizer", "organizer", "storage bins"], zh=["收纳盒", "收纳"],
                              benefit="a clutter-free space", pain="a messy closet", visual="clear acrylic storage bins", setting="closet"),
    # ---- pets ----
    "cat_toy": dict(category="pets", name="cat toy", en=["cat toy", "cat wand", "feather toy"], zh=["猫玩具", "逗猫棒"],
                    benefit="a happy, active cat", pain="a bored cat scratching furniture", visual="a feather wand cat toy", setting="living room"),
    "dog_food": dict(category="pets", name="dog food", en=["dog food", "kibble", "dog treats"], zh=["狗粮", "狗零食"],
                     benefit="a healthier, shinier coat", pain="a picky eater dog", visual="a bag of grain-free dog food", setting="kitchen"),
    "pet_grooming_brush": dict(category="pets", name="pet grooming brush", en=["grooming brush", "pet brush", "deshedding brush"], zh=["宠物梳", "梳毛刷", "宠物刷"],
                               benefit="less shedding", pain="fur all over your clothes", visual="a self-cleaning grooming brush", setting="living room"),
    # ---- outdoor ----
    "camping_tent": dict(category="outdoor", name="camping tent", en=["camping tent", "tent"], zh=["露营帐篷", "帐篷"],
                         benefit="setup in under 2 minutes", pain="tents that take forever to pitch", visual="a green dome tent", setting="forest campsite"),
    "hiking_backpack": dict(category="outdoor", name="hiking backpack", en=["hiking backpack", "backpack", "daypack"], zh=["徒步背包", "登山包", "背包"],
                            benefit="all-day carrying comfort", pain="sore shoulders on long hikes", visual="a 40L hiking backpack", setting="mountain trail"),
    "water_bottle": dict(category="outdoor", name="water bottle", en=["water bottle", "insulated bottle", "tumbler"], zh=["保温杯", "水杯", "水壶"],
                         benefit="ice-cold water for 24 hours", pain="warm water on a hot hike", visual="a matte insulated water bottle", setting="hiking trail"),
    # ---- gaming ----
    "gaming_headset": dict(category="gaming", name="gaming headset", en=["gaming headset", "headset"], zh=["游戏耳机", "电竞耳机", "耳麦"],
                           benefit="hearing every footstep", pain="teammates who can't hear you", visual="an RGB gaming headset", setting="gaming setup"),
    "game_controller": dict(category="gaming", name="game controller", en=["game controller", "controller", "gamepad"], zh=["游戏手柄", "手柄"],
                            benefit="zero input lag", pain="stick drift", visual="a translucent game controller", setting="gaming setup"),
}

CATEGORIES: dict[str, dict] = {
    "beauty": dict(zh=["美妆", "护肤", "彩妆", "化妆"], en=["beauty", "skincare", "makeup"],
                   formats=["unboxing", "review", "tutorial", "before_after", "grwm", "haul", "comparison", "skit"],
                   tags=["beautytok", "skincare", "makeup"]),
    "fashion": dict(zh=["时尚", "穿搭", "服饰"], en=["fashion", "outfit", "style"],
                    formats=["haul", "grwm", "review", "unboxing", "vlog", "skit", "comparison"],
                    tags=["fashiontok", "ootd", "styleinspo"]),
    "food": dict(zh=["美食", "食品", "吃播"], en=["food", "foodie", "snack"],
                 formats=["recipe", "review", "asmr", "vlog", "comparison", "skit", "unboxing"],
                 tags=["foodtok", "easyrecipe", "foodie"]),
    "fitness": dict(zh=["健身", "运动", "减脂"], en=["fitness", "workout", "gym"],
                    formats=["tutorial", "before_after", "review", "vlog", "skit"],
                    tags=["fittok", "homeworkout", "gymtok"]),
    "tech": dict(zh=["科技", "数码"], en=["tech", "gadget", "gadgets"],
                 formats=["unboxing", "review", "comparison", "tutorial", "asmr", "skit"],
                 tags=["techtok", "gadgets", "desksetup"]),
    "home": dict(zh=["家居", "居家", "家装"], en=["home", "home decor", "room"],
                 formats=["before_after", "review", "unboxing", "asmr", "tutorial", "vlog"],
                 tags=["hometok", "roomdecor", "cleantok"]),
    "pets": dict(zh=["宠物", "萌宠", "猫咪", "狗狗"], en=["pet", "pets", "cat", "dog"],
                 formats=["skit", "review", "unboxing", "vlog", "before_after"],
                 tags=["pettok", "catsoftiktok", "dogsoftiktok"]),
    "outdoor": dict(zh=["户外", "露营", "徒步"], en=["outdoor", "outdoors", "camping", "hiking"],
                    formats=["tutorial", "review", "vlog", "unboxing", "comparison"],
                    tags=["camping", "hikingtok", "outdoors"]),
    "gaming": dict(zh=["游戏", "电竞"], en=["gaming", "gamer", "esports"],
                   formats=["review", "unboxing", "comparison", "skit"],
                   tags=["gamingtok", "gamer", "setup"]),
}

# 内容形式。zh/en 为查询侧关键词；label 用于展示；search_terms 用于检索扩展。
FORMATS: dict[str, dict] = {
    "unboxing": dict(label="开箱", zh=["开箱"], en=["unboxing", "unbox"], search_terms=["unboxing", "just arrived"]),
    "review": dict(label="测评", zh=["真实测评", "测评", "评测", "种草", "试用", "试色", "吃播"], en=["honest review", "reviews", "review", "worth it"],
                   search_terms=["honest review", "worth it"]),
    "tutorial": dict(label="教程", zh=["使用教程", "教程", "教学", "怎么用", "搭建"], en=["tutorials", "tutorial", "how to", "how-to", "setup", "set up", "step by step"],
                     search_terms=["tutorial", "step by step", "how to"]),
    "before_after": dict(label="前后对比", zh=["前后对比", "效果对比", "改造", "前后"], en=["before and after", "before/after", "before & after", "transformation", "makeover"],
                         search_terms=["before and after", "transformation", "results"]),
    "grwm": dict(label="GRWM", zh=["GRWM", "grwm", "一起化妆", "出门准备"], en=["get ready with me", "grwm"], search_terms=["get ready with me", "grwm"]),
    "vlog": dict(label="Vlog", zh=["vlog", "Vlog", "日常", "记录"], en=["day in my life", "vlog"], search_terms=["day in my life", "vlog"]),
    "skit": dict(label="短剧", zh=["短剧", "搞笑", "情景剧", "段子"], en=["skits", "skit", "comedy", "funny"], search_terms=["skit", "funny", "when you"]),
    "comparison": dict(label="对比测评", zh=["对比测评", "横评", "对比", "比较"], en=["comparison", "compare", "versus", "vs"],
                       search_terms=["vs", "compared side by side"]),
    "haul": dict(label="合集/Haul", zh=["购物分享", "合集"], en=["haul"], search_terms=["haul", "everything i bought"]),
    "recipe": dict(label="食谱", zh=["食谱", "菜谱", "做法", "教你做"], en=["recipes", "recipe"], search_terms=["recipe", "let's make"]),
    "asmr": dict(label="ASMR", zh=["ASMR", "asmr", "解压", "助眠"], en=["asmr", "satisfying"], search_terms=["asmr", "satisfying sounds"]),
}

# 查询扩展时的「相关形式」：客户要 A，通常也能接受 B。
RELATED_FORMATS: dict[str, list[str]] = {
    "unboxing": ["review"], "review": ["comparison"], "comparison": ["review"], "tutorial": ["review"],
    "before_after": ["review"], "grwm": ["tutorial"], "haul": ["unboxing"], "vlog": ["review"],
    "skit": [], "recipe": ["review"], "asmr": ["unboxing"],
}

HOOKS: dict[str, str] = {
    "question": "提问式", "bold_claim": "强断言", "pov": "POV 代入", "problem_solution": "痛点-解决",
    "listicle": "清单体", "visual_reveal": "视觉悬念", "trend_audio": "热门音乐",
}

REGIONS: dict[str, dict] = {
    "US": dict(zh=["美国"], en=["United States", "USA", "US", "America", "American"], lang="en"),
    "UK": dict(zh=["英国"], en=["United Kingdom", "UK", "Britain", "British"], lang="en"),
    "CA": dict(zh=["加拿大"], en=["Canada", "Canadian"], lang="en"),
    "AU": dict(zh=["澳大利亚", "澳洲"], en=["Australia", "Australian"], lang="en"),
    "SG": dict(zh=["新加坡"], en=["Singapore"], lang="en"),
    "PH": dict(zh=["菲律宾"], en=["Philippines", "Filipino"], lang="en"),
    "MY": dict(zh=["马来西亚"], en=["Malaysia"], lang="ms"),
    "ID": dict(zh=["印尼", "印度尼西亚"], en=["Indonesia", "Indonesian"], lang="id"),
    "TH": dict(zh=["泰国"], en=["Thailand", "Thai"], lang="th"),
    "VN": dict(zh=["越南"], en=["Vietnam", "Vietnamese"], lang="vi"),
    "DE": dict(zh=["德国"], en=["Germany", "German"], lang="de"),
    "FR": dict(zh=["法国"], en=["France", "French"], lang="fr"),
    "JP": dict(zh=["日本"], en=["Japan", "Japanese"], lang="ja"),
    "BR": dict(zh=["巴西"], en=["Brazil", "Brazilian"], lang="pt"),
    "MX": dict(zh=["墨西哥"], en=["Mexico", "Mexican"], lang="es"),
}

REGION_GROUPS: dict[str, list[str]] = {
    "东南亚": ["SG", "PH", "MY", "ID", "TH", "VN"], "southeast asia": ["SG", "PH", "MY", "ID", "TH", "VN"], "SEA": ["SG", "PH", "MY", "ID", "TH", "VN"],
    "欧美": ["US", "UK", "CA", "DE", "FR"], "北美": ["US", "CA"], "north america": ["US", "CA"],
    "欧洲": ["UK", "DE", "FR"], "europe": ["UK", "DE", "FR"], "european": ["UK", "DE", "FR"],
    "拉美": ["BR", "MX"], "latin america": ["BR", "MX"], "latam": ["BR", "MX"],
}

# 品牌安全问题与风险等级（参考行业通用的 GARM 风险分级思路做了简化）
SAFETY_ISSUES: dict[str, dict] = {
    "dangerous_stunt": dict(tier="high", label="危险行为"),
    "medical_claim": dict(tier="medium", label="夸大功效/医疗宣称"),
    "profanity": dict(tier="medium", label="脏话"),
    "alcohol": dict(tier="medium", label="酒精"),
    "engagement_bait": dict(tier="low", label="诱导互动"),
}
RISK_ORDER = {"none": 0, "low": 1, "medium": 2, "high": 3}

# 投放上更看重的属性（用于打分）
HOOK_STRENGTH = {"problem_solution": 0.9, "bold_claim": 0.8, "question": 0.8, "visual_reveal": 0.75,
                 "listicle": 0.7, "pov": 0.65, "trend_audio": 0.5, None: 0.3}
FORMAT_CONVERSION_FIT = {"before_after": 0.95, "review": 0.9, "tutorial": 0.9, "unboxing": 0.85, "comparison": 0.85,
                         "recipe": 0.8, "grwm": 0.75, "haul": 0.7, "asmr": 0.6, "skit": 0.6, "vlog": 0.55, None: 0.4}

# 达人分层（粉丝量）
TIERS = [("nano", 0, 10_000), ("micro", 10_000, 100_000), ("mid", 100_000, 500_000),
         ("macro", 500_000, 1_000_000), ("mega", 1_000_000, 10**12)]


def follower_tier(followers: int) -> str:
    for name, lo, hi in TIERS:
        if lo <= followers < hi:
            return name
    return "mega"


def products_of(category: str) -> list[str]:
    return [pid for pid, p in PRODUCTS.items() if p["category"] == category]
