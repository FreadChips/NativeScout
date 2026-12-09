"""全局路径与 Harness 配置。

HarnessConfig 把「Agent 外面那一圈脚手架」全部参数化：哪些节点开启、检索模式、循环步数上限、
上下文预算、工具超时……这样同一套代码可以跑出多个变体做消融实验（ablation），用数据决定怎么迭代。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
SKILLS_DIR = Path(__file__).resolve().parent / "skills"


@dataclass(frozen=True)
class HarnessConfig:
    name: str = "full"
    use_intent: bool = True          # 意图理解节点（结构化 brief）
    use_planner: bool = True         # 任务规划 / 查询扩展节点
    use_critic: bool = True          # 评审节点：代码硬校验 + LLM 软评审，不通过则打回重搜
    use_rerank: bool = True          # 暴露 rerank 工具（多信号精排 + MMR 多样性）
    use_skills: bool = True          # 暴露 Skills（按需加载的领域工作流说明）
    use_memory: bool = True          # 长期记忆（广告主偏好）注入与生效
    retrieval_mode: str = "hybrid"   # hybrid | bm25 | vector
    max_react_steps: int = 10        # ReAct 单轮最多 LLM 步数（防死循环）
    max_critic_rounds: int = 2       # 评审打回最多几次
    search_top_k: int = 20           # 每次检索返回条数（结果写入工作集，只回传精简卡片）
    context_budget_tokens: int = 24_000   # 超出后对工作记忆做摘要并开启新 episode
    tool_timeout_s: float = 8.0
    parallel_tools: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


VARIANTS: dict[str, HarnessConfig] = {
    "full": HarnessConfig(),
    "no_planner": HarnessConfig(name="no_planner", use_planner=False),
    "no_critic": HarnessConfig(name="no_critic", use_critic=False),
    "no_rerank": HarnessConfig(name="no_rerank", use_rerank=False),
    "bm25_only": HarnessConfig(name="bm25_only", retrieval_mode="bm25"),
    "vector_only": HarnessConfig(name="vector_only", retrieval_mode="vector"),
    "single_agent": HarnessConfig(name="single_agent", use_intent=False, use_planner=False, use_critic=False, use_skills=False),
}


def variant(name: str, **overrides) -> HarnessConfig:
    return replace(VARIANTS[name], **overrides) if overrides else VARIANTS[name]
