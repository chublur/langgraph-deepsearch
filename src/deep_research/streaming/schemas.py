"""SSE 流式事件类型定义 — 与 frontend App.vue / backend agent.py 对齐。

mapper.py 构造的事件必须符合此处的 TypedDict 结构。
"""

from __future__ import annotations

from typing import Any, Literal, Required, TypedDict

class TodoTaskPayload(TypedDict, total=False):
    """todo_list 中单个任务。"""
    id: int
    title: str
    intent: str
    query: str
    status: str
    summary: str | None
    sources_summary: str | None
    note_id: str | None
    note_path: str | None
    stream_token: str | None


class StreamMeta(TypedDict, total=False):
    """多个事件共用的可选元数据。"""
    step: int
    task_id: int
    note_id: str
    note_path: str
    stream_token: str


class StatusEvent(StreamMeta):
    type: Literal["status"]
    message: str


class TodoListEvent(TypedDict):
    type: Literal["todo_list"]
    tasks: list[TodoTaskPayload]
    step: int  # 可选，用 total=False 也行


class TaskStatusEvent(StreamMeta, total=False):
    """任务状态变更；title/summary 等按 status 按需填充。"""
    type: Required[Literal["task_status"]]
    status: Required[str]  # in_progress | completed | skipped | failed
    title: str
    intent: str
    summary: str
    sources_summary: str
    detail: str


class SourcesEvent(StreamMeta, total=False):
    """搜索完成；latest_sources 为主展示字段。"""
    type: Required[Literal["sources"]]
    latest_sources: Required[str]
    raw_context: str
    backend: str
    sources_summary: str  # 兼容字段


class TaskSummaryChunkEvent(StreamMeta):
    type: Literal["task_summary_chunk"]
    content: str


class ToolCallEvent(StreamMeta):
    type: Literal["tool_call"]
    event_id: int
    agent: str
    tool: str
    parameters: dict[str, Any]
    result: str


class FinalReportEvent(TypedDict, total=False):
    type: Literal["final_report"]
    report: str
    note_id: str
    note_path: str


class DoneEvent(TypedDict):
    type: Literal["done"]


class ErrorEvent(TypedDict):
    type: Literal["error"]
    detail: str


StreamEvent = (
    StatusEvent
    | TodoListEvent
    | TaskStatusEvent
    | SourcesEvent
    | TaskSummaryChunkEvent
    | ToolCallEvent
    | FinalReportEvent
    | DoneEvent
    | ErrorEvent
)