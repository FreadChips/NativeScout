# NativeScout Mini：一个文件看懂核心

完整版有 40 多个文件，第一次看容易迷路。这里把骨架压缩成**一个 400 行的 Python 文件**，只用标准库，不用装任何东西。

```powershell
python mini/nativescout_mini.py
```

```powershell
python mini/nativescout_mini.py "英国 帐篷 开箱"
```

## 一句话

广告主说一句话，系统要从海量达人视频里找出「对产品、对形式、对市场、安全、有投放价值」的素材。分两段：

```
离线：原始视频 ──① 挖掘漏斗──▶ 素材库
在线：广告主需求 ──④ Agent──▶ 调 ③ 工具 ──▶ ② 检索素材库 ──▶ 评审 ──▶ 结果
                                       ⑤ 评测：证明每个环节有用
```

## 建议 15 分钟读法

按文件里的顺序从上往下读，每块只要抓住一个点：

| 块 | 函数 | 抓住这一点就够了 |
|---|---|---|
| ① 挖掘 | `mine()` | **漏斗**：便宜的步骤（规则过滤）处理全部，贵的步骤只处理幸存者。安全快检只看文字，所以会漏掉画面里的问题 |
| ② 检索 | `search()` | **先硬过滤再排序**：市场、粉丝量这种必须满足的条件用代码筛，不靠打分 |
| ③ 工具 | `TOOLS` / `call_tool()` | **工具只回传精简卡片**，完整数据留在 `Ctx` 里；提交时校验 id 防幻觉；出错返回结构化错误让模型自己改 |
| ④ Agent | `policy()` | **★ 这是 LLM 的位置**：输入需求 + 工具结果 + 评审反馈，输出下一步调哪个工具。其余全是 Harness |
| ④ Agent | `critic()` | **能用代码判的不交给模型**：深度安全检查、同达人不超过 2 条。不通过就把反馈交回 `policy()` 重来 |
| ⑤ 评测 | `evaluate()` | **消融**：同一批查询，去掉一个组件看指标变化。这是证明设计有用的唯一办法 |

跑出来的评测结果：

| 配置 | 准确率@5 | 违规率 | 同达人扎堆 | 工具调用 |
|---|---|---|---|---|
| 完整版（有评审） | 0.93 | 0% | 0% | 3.4 |
| 去掉评审 | 0.85 | 15% | 62% | 2.1 |

示例 1 的轨迹最值得看：第 1 轮模型直接提交，评审用深检抓到一条画面里有啤酒瓶的视频、一个达人占了 3 条，打回；第 2 轮模型先深检全部候选再提交，通过。

## 核心概念速查

- **ReAct**：想 → 做 → 看 → 再想，循环直到完成。对应 `react()`，就是一个 for 循环。
- **Agent = LLM + Harness**：LLM 只负责「下一步做什么」（`policy()`）；循环、工具、校验、记忆、兜底都是工程代码。Agent 工程的主要工作就是写 Harness。
- **Context Engineering**：控制塞给模型的信息。这里体现为工具只回传卡片、完整数据留在工作集里。
- **Memory**：`Session` 记住上一轮需求和已展示结果，所以「再来几个」能接着找、不重复。
- **Multi-Agent**：完整版里意图理解、规划、执行、评审是不同角色，各自有专门的 prompt。Mini 里它们是不同函数，思路相同。

## Mini 和完整版对照

读懂 Mini 之后，想深入哪块就去完整版对应的位置：

| Mini 里 | 完整版里多了什么 | 位置 |
|---|---|---|
| 字符串去重 | SimHash + LSH 抓「改了几个字」的近重复 | `adagent/mining/dedup.py` |
| 词表打标签 | 可切换为 LLM 抽取，带缓存和并发控制 | `adagent/mining/extract.py` |
| 三项打分 | 可解释打分卡，按品类算百分位 | `adagent/mining/scoring.py` |
| 关键词重合 | 手写 BM25 + 向量检索 + RRF 融合 | `adagent/index/` |
| 3 个工具 | 8 个工具，带参数 schema 校验、超时、重试、缓存；3 个按需加载的 Skills | `adagent/tools/` |
| `understand()` 词表匹配 | LLM 结构化输出 + 规则降级 | `adagent/agent/orchestrator.py`、`nlu.py` |
| `plan()` 一行 | 先探测搜索空间大小，小空间走规则、大空间让 LLM 拆查询 | `adagent/agent/planner.py` |
| `policy()` 规则模拟 | 真的调 Claude（tool_use），或同等输入的 Mock 策略 | `adagent/llm/` |
| 两条代码硬校验 | 硬校验 + LLM 软评审（相关性打分） | `adagent/agent/critic.py` |
| for 循环串流程 | LangGraph 风格状态图、上下文超预算压缩、并行工具调用 | `adagent/agent/graph.py` |
| print 日志 | 嵌套 span 追踪、P50/P95 指标、网页实时轨迹 | `adagent/observability/` |
| 2 个配置、3 个指标 | 7 个配置，P/R/nDCG/投放价值/违规率/成本，LLM 打分 | `adagent/harness/` |

## 把 `policy()` 换成真的 Claude，大概长这样

```python
resp = client.messages.create(
    model="claude-opus-5-5", max_tokens=2000,
    system="你是素材搜索 Agent……", tools=[search_creatives_schema, check_safety_schema, submit_schema],
    messages=history,  # 需求 + 之前每次的 tool_use / tool_result + 评审反馈
)
actions = [(b.name, b.input) for b in resp.content if b.type == "tool_use"]
```

其余代码一行不用改。这就是「Harness 和模型解耦」的意思，完整版的 `adagent/llm/anthropic_llm.py` 就是这么做的。
