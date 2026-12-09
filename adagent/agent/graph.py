"""极简状态图执行器（LangGraph 风格）。

LangGraph 的核心抽象就三样：共享 State、节点（State → State）、边（含条件路由）。
这里用 60 行实现同样的语义，好处是每一步都看得见：节点进出都会发事件，前端据此画出执行轨迹。
迁移到 LangGraph 时：节点函数基本不用改，StateGraph/add_node/add_conditional_edges 一一对应。
"""
from __future__ import annotations

from typing import Any, Awaitable, Callable

END = "__end__"
Node = Callable[[Any], Awaitable[Any]]
Router = Callable[[Any], str]


class StateGraph:
    def __init__(self) -> None:
        self.nodes: dict[str, Node] = {}
        self.edges: dict[str, str | Router] = {}
        self.entry: str | None = None

    def add_node(self, name: str, fn: Node) -> "StateGraph":
        self.nodes[name] = fn
        if self.entry is None:
            self.entry = name
        return self

    def add_edge(self, src: str, dst: str) -> "StateGraph":
        self.edges[src] = dst
        return self

    def add_conditional_edges(self, src: str, router: Router) -> "StateGraph":
        self.edges[src] = router
        return self

    def describe(self) -> dict:
        return {"entry": self.entry, "nodes": list(self.nodes),
                "edges": {k: (v if isinstance(v, str) else f"<router {getattr(v, '__name__', 'fn')}>") for k, v in self.edges.items()}}

    async def run(self, state: Any, on_node: Callable[[str, str], None] | None = None, max_hops: int = 32) -> Any:
        node = self.entry
        hops = 0
        while node and node != END:
            hops += 1
            if hops > max_hops:          # 防御：路由写错导致的死循环
                raise RuntimeError(f"graph exceeded {max_hops} hops")
            if on_node:
                on_node(node, "start")
            state = await self.nodes[node](state)
            if on_node:
                on_node(node, "end")
            edge = self.edges.get(node, END)
            node = edge if isinstance(edge, str) else edge(state)
        return state
