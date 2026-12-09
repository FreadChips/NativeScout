# NativeScout · 达人原生素材 Agentic 搜索

> 用 LLM / 多模态能力从海量达人原生内容里**挖掘**可投放素材，再用一个 **Agentic Content 搜索框架**帮广告主找到合适的原生创意，
> 并配套 **Harness 评测体系**用数据驱动迭代。全部可离线运行、评测可复现；接入 Claude 后同一套代码切换为真实 LLM。

```
广告主："帮我找美国达人的护肤精华开箱或测评视频，产品露出要明显"
  ① 意图理解  → {product: serum, formats: [unboxing, review], regions: [US], product_visible: true, ...}
  ② 任务规划  → 探测硬过滤后的搜索空间（12 条，小空间）→ 2 路聚焦子查询 + 推荐 brand_safety_audit 技能
  ③ ReAct     → 并行检索 ×2 → 多模态品牌安全深检 → 多信号精排 + MMR → 提交 Top 8
  ④ 评审      → 代码硬校验（市场/粉丝/深检/去重/同达人）+ LLM 软评审 → 不通过则打回修正
  ⑤ 汇总      → 8 条素材 + 推荐理由 + 成本/延迟/token 统计
```

> 🌱 **第一次看？先读 [mini/](mini/README.md)**：一个 400 行、只用标准库的文件，把下面整套系统的骨架讲清楚，15 分钟读完。

## 一分钟看懂

| 能力点 | 本项目里的实现 | 入口 |
|---|---|---|
| 原生内容挖掘（LLM + 多模态） | 7 段漏斗：预过滤 → SimHash+LSH 去重 → 多模态文档 → 标签抽取（规则/LLM）→ 品牌安全快检 → 可解释投放价值打分 → 价值门槛 | `adagent/mining/` · ⛏ 内容挖掘页 |
| Agentic 搜索框架（意图/规划/工具/检索/筛选） | LangGraph 风格状态图：intent → plan → ReAct search → critic ⟲ → finalize | `adagent/agent/` · 🔍 搜索页 |
| 工具集 Tools / Skills | 8 个业务工具（统一校验/超时/重试/缓存/追踪/结果压缩）+ 3 个按需加载的 Skills | `adagent/tools/`、`adagent/skills/` |
| Harness 与评测 | 7 个 Harness 变体消融；分级标签自动生成；P/R/nDCG/Value/违规率/成功率/成本；LLM-as-judge | `adagent/harness/` · 📊 评测看板 |
| 性能 / 稳定性 / 可观测性 | async 并行工具调用、LRU 缓存、超时重试、LLM 失败降级、嵌套 span trace、P50/P95 指标、SSE 实时轨迹 | `adagent/observability/` · 🧠 页 |
| ReAct / Multi-Agent / Context Engineering / Memory | 见 [学习手册](docs/LEARNING_GUIDE.md)，每个概念都指向代码 | `docs/` |
| 加分：搜索 / 推荐 / RAG | BM25（手写）+ 向量 + RRF 融合、文档扩展、多信号精排、MMR | `adagent/index/`、`tools/catalog.py` |

## 快速开始

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m adagent.server.app
```

打开 http://127.0.0.1:8000 。首次启动会自动生成模拟数据并跑一遍挖掘链路（几秒）。默认使用离线的 **Mock 策略模型**，不需要任何 API Key。

其它常用命令：

```powershell
.venv\Scripts\python data\generate_corpus.py          # 重新生成模拟 TikTok 内容 + 评测集
.venv\Scripts\python -m adagent.mining.pipeline       # 跑挖掘链路，输出 data/creatives.jsonl + 报告
.venv\Scripts\python -m adagent.harness.runner        # 跑全部 7 个变体的消融评测 → reports/latest.md
.venv\Scripts\python -m pytest -q                     # 21 个测试
```

### 接入 Claude

```powershell
ant auth login          # 或设置 ANTHROPIC_API_KEY
$env:ADAGENT_LLM = "anthropic"
.venv\Scripts\python -m adagent.server.app
.venv\Scripts\python -m adagent.harness.runner --variants full,no_critic --llm anthropic --judge
.venv\Scripts\python -m adagent.mining.pipeline --llm-sample 50 --llm anthropic   # 抽样对比 LLM 与规则抽取
```

默认模型 `claude-opus-5-5`（`ADAGENT_MODEL` 可改）。用官方 `anthropic` SDK + Messages API 手写 Agent 循环——Harness 本身就是这个项目要展示的东西，所以没有用托管 Agent。
意图/规划/评审用结构化输出（`output_config.format`），各环节用不同 `effort`；system prompt 稳定段打 `cache_control`；开启了服务端 refusal fallback（beta）。

> ⚠️ Claude 模式的代码按官方 SDK 文档编写，但作者本地没有接 key 跑过端到端；Mock 模式下全部流程、测试与评测已验证。

## 当前评测结果（Mock 策略模型，28 条查询）

| 变体 | P@8 | R@8 | nDCG@8 | Value@8 | 违规率 | 成功率 | LLM 调用 |
|---|---|---|---|---|---|---|---|
| **full** | 0.957 | 0.842 | 0.917 | 0.632 | **0.000** | **0.962** | 8.71 |
| no_planner | 0.957 | 0.842 | 0.916 | 0.632 | 0.000 | 0.962 | 8.71 |
| no_critic | 0.832 | 0.760 | 0.819 | 0.651 | 0.146 | 0.231 | 4.54 |
| no_rerank | 0.957 | 0.876 | 0.932 | 0.601 | 0.000 | 0.962 | 6.93 |
| bm25_only | 0.957 | 0.837 | 0.915 | 0.629 | 0.000 | 0.962 | 8.71 |
| vector_only | 0.957 | 0.832 | 0.911 | 0.628 | 0.000 | 0.962 | 8.89 |
| single_agent | 0.817 | 0.644 | 0.757 | 0.674 | 0.159 | 0.038 | 3.00 |

怎么读：去掉评审，违规率从 0 升到 14.6%（入库快检看不到贴纸/画面里的违规）；去掉精排，相关性略升但投放价值下降（精排在做取舍）；
单 Agent 没有结构化意图/规划/评审，召回和安全都最差。这些结论是怎么一步步得到的（包括被评测否决的改动）见 **[迭代记录](docs/ITERATION_LOG.md)**。

## 目录

```
adagent/
  taxonomy.py          业务分类体系（品类/产品/形式/钩子/地区/品牌安全）
  nlu.py               规则查询理解（Mock 的意图能力 + 真实模式的降级方案）
  mining/              内容挖掘：perception · extract · safety · scoring · dedup · pipeline
  index/               检索：bm25（手写）· embedding（特征哈希）· store（过滤 + RRF 混合检索）
  tools/               工具运行时 base · 业务工具 catalog · skills 加载
  skills/*.md          按需加载的领域工作流（达人审核 / 品牌安全审计 / 趋势洞察）
  agent/               state · prompts · planner · critic · memory · graph · orchestrator
  llm/                 base（provider 无关）· anthropic_llm · mock_llm
  harness/             labels · metrics · judge · runner
  observability/       tracing（span / 事件 / 指标）
  server/              FastAPI + SSE + 单页前端
data/                  generate_corpus.py · raw/ · eval/ · creatives.jsonl · mining_report.json
reports/               latest.* + 每次迭代的报告
docs/                  LEARNING_GUIDE · ITERATION_LOG
tests/                 21 个测试
```

## 设计取舍

1. **约束分层**：能用代码判定的（市场、粉丝量、深度品牌安全、去重）绝不交给模型；会话已展示内容、广告主屏蔽名单这类「模型看不到的约束」由工具层强制注入。
2. **工作集放在上下文之外**：检索结果只回传精简卡片 + id，细节按需取；上下文超预算时把工作记忆摘要成新 episode——状态不丢，上下文不膨胀。
3. **Append-only 历史**：工具结果在写入时就压缩，评审反馈追加而不是改写历史——对 prompt cache 和 thinking 块都友好。
4. **级联**：入库全量跑便宜的文本快检，最终短名单才跑贵的多模态深检；评测证明去掉深检违规率明显上升。
5. **评测先行、可被推翻**：7 个变体消融 + 逐查询热力图；RRF 累加这种「看起来合理」的改动被评测否决后回滚；发现评测只看相关性会误判精排，于是补了 Value 指标。

## 数据说明

数据是合成的：模拟 TikTok 式短视频经过「多模态感知层」后的中间表示（ASR 转写、关键帧 VLM 描述 + 贴纸 OCR、互动数据、达人画像），
不包含任何真实平台数据或真实账号。合成数据自带隐变量真值，因此评测标签可以自动生成，同时刻意加入了噪声（约 20% 内容只靠画面表达形式、
一半品牌安全问题只出现在画面里、搬运重发、刷量达人），让规则、检索和 Agent 都有真实的失败模式。
