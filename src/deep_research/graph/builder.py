"""组装并编译 LangGraph 工作流。"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from deep_research.graph.nodes.plan import plan_tasks
from deep_research.graph.nodes.report import generate_report
from deep_research.graph.nodes.research import research_task
from deep_research.graph.state import ResearchState


def build_graph():
    """构建 MVP 线性图：plan → research → report。

    当前为顺序执行（research 节点内 for 循环所有 task）。
    后续可升级为 Send API 并行，见 docs/LANGGRAPH_MIGRATION_GUIDE.md §3.2。
    """
    workflow = StateGraph(ResearchState)

    workflow.add_node("plan", plan_tasks)          # 规划：主题 → todo_items
    workflow.add_node("research", research_task)   # 研究：搜索 + 逐任务总结
    workflow.add_node("report", generate_report)   # 报告：汇总 → Markdown

    workflow.add_edge(START, "plan")
    workflow.add_edge("plan", "research")
    workflow.add_edge("research", "report")
    workflow.add_edge("report", END)

    return workflow.compile()


# 默认编译实例，供 main.py / 测试直接 import
graph = build_graph()
