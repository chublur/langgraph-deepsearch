"""LangGraph state definitions — implement fields per docs/LANGGRAPH_MIGRATION_GUIDE.md."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class TodoItem(TypedDict, total=False):
    """Single research task (mirrors backend/src/models.py TodoItem)."""

    id: int
    title: str
    intent: str
    query: str
    status: str
    summary: str | None
    sources_summary: str | None
    note_id: str | None
    note_path: str | None


class ResearchState(TypedDict, total=False):
    """Global graph state passed between nodes."""

    research_topic: str
    todo_items: list[TodoItem]
    web_research_results: Annotated[list[str], operator.add]
    sources_gathered: Annotated[list[str], operator.add]
    research_loop_count: int
    structured_report: str | None
    report_note_id: str | None
    report_note_path: str | None
    # LangGraph 并行 Map-Reduce 时可增加：
    # task_results: Annotated[list[dict], operator.add]
