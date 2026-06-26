"""报告节点 — 汇总各任务总结，生成最终 Markdown 研究报告。

对标 backend/src/services/reporter.py。
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from deep_research.graph.state import ResearchState
from deep_research.llm import my_llm
from deep_research.prompts import report_writer_instructions
from deep_research.utils import strip_tool_calls

# 空字段兜底文案，与 backend reporter 保持一致
_EMPTY_SUMMARY = "暂无可用信息"
_EMPTY_SOURCES = "暂无来源"
_EMPTY_REPORT = "报告生成失败，请检查输入。"


def splice_task_info(state: ResearchState) -> str:
    """将各任务的 title / intent / summary / sources 拼成 Markdown 块。"""
    tasks_block: list[str] = []
    for task in state.get("todo_items", []):
        summary_block = task.get("summary") or _EMPTY_SUMMARY
        sources_block = task.get("sources_summary") or _EMPTY_SOURCES
        tasks_block.append(
            f"### 任务 {task.get('id', '')}: {task.get('title', '')}\n"
            f"- 任务目标：{task.get('intent', '')}\n"
            f"- 检索查询：{task.get('query', '')}\n"
            f"- 执行状态：{task.get('status', '')}\n"
            f"- 任务总结：\n{summary_block}\n"
            f"- 来源概览：\n{sources_block}\n"
        )
    return "".join(tasks_block)


def _build_report_prompt(state: ResearchState) -> str:
    """组装传给 LLM 的 user message，含研究主题与任务概览。"""
    topic = state.get("research_topic") or "未知主题"
    tasks_block = splice_task_info(state)
    if not tasks_block.strip():
        tasks_block = "- 暂无已完成任务\n"
    return (
        f"研究主题：{topic}\n"
        f"任务概览：\n{tasks_block}\n"
        "请根据以上信息，按 system prompt 中的 REPORT_TEMPLATE 撰写结构化研究报告。"
    )


def generate_report(state: ResearchState) -> dict[str, Any]:
    """LangGraph report 节点：输入 todo_items，输出 structured_report。"""
    llm = my_llm()
    response = llm.invoke(
        [
            SystemMessage(content=report_writer_instructions.strip()),
            HumanMessage(content=_build_report_prompt(state)),
        ]
    )
    raw = response.content
    text = raw if isinstance(raw, str) else str(raw)
    # 去除模型可能残留的 [TOOL_CALL:...] 标记（MVP 未启用 note 工具）
    report = strip_tool_calls(text.strip()) or _EMPTY_REPORT
    return {"structured_report": report}
