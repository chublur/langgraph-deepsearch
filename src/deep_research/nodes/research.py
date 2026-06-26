"""研究节点 — 对每个 todo 任务执行搜索并生成 LLM 总结。

对标 backend/src/agent.py 中的 _execute_task。
MVP 在单节点内 for 循环处理全部 task；并行版见迁移指南阶段 7。
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from deep_research.graph.state import ResearchState, TodoItem
from deep_research.llm import my_llm
from deep_research.prompts import task_summarizer_instructions
from deep_research.tools.search import dispatch_search, prepare_research_context
from deep_research.utils import strip_tool_calls


def _build_summary_prompt(state: ResearchState, task: TodoItem, context: str) -> str:
    """组装单任务总结的 user message。"""
    topic = state.get("research_topic") or ""
    return (
        f"任务主题：{topic}\n"
        f"任务名称：{task.get('title', '')}\n"
        f"任务目标：{task.get('intent', '')}\n"
        f"检索查询：{task.get('query', '')}\n"
        f"任务上下文：\n{context}\n"
        "请根据以上信息，按 system prompt 中的格式返回 Markdown 任务总结。"
    )


def summarize_one_task(state: ResearchState, task: TodoItem, context: str) -> str:
    """基于 Tavily 搜索上下文，为单个任务调用 LLM 生成 Markdown 总结。"""
    llm = my_llm()
    response = llm.invoke(
        [
            SystemMessage(content=task_summarizer_instructions.strip()),
            HumanMessage(content=_build_summary_prompt(state, task, context)),
        ]
    )
    raw = response.content
    text = raw if isinstance(raw, str) else str(raw)
    summary = strip_tool_calls(text.strip())
    return summary or "暂无可用信息"


def research_task(state: ResearchState) -> dict[str, Any]:
    """LangGraph research 节点：遍历 todo_items，搜索 → 总结 → 更新 state。"""
    updates = {
        "web_research_results": [],
        "sources_gathered": [],
        "research_loop_count": 0,
    }
    completed: list[TodoItem] = []

    for task in state.get("todo_items", []):
        payload, notices, answer_text, backend = dispatch_search(
            task.get("query", ""), state.get("research_loop_count", 0)
        )
        # 无搜索结果时跳过 LLM 总结，避免空上下文浪费 token
        if not payload or not payload.get("results"):
            task["status"] = "skipped"
            completed.append(task)
            continue

        sources_summary, context = prepare_research_context(payload, answer_text)
        summary = summarize_one_task(state, task, context)

        task["status"] = "completed"
        task["summary"] = summary
        task["sources_summary"] = sources_summary
        updates["web_research_results"].append(context)
        updates["sources_gathered"].append(sources_summary)
        updates["research_loop_count"] += 1
        completed.append(task)

    return {**updates, "todo_items": completed}
