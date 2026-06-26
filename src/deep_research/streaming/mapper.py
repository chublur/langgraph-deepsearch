"""LangGraph 运行过程 → 前端 SSE 事件（MVP：节点级进度）。

MVP 策略：
- 使用 graph.astream(stream_mode="updates") 监听 plan / research / report 节点完成
- research 节点一次性返回全部 task 结果，mapper 按 task 顺序补发 in_progress / sources / completed
- 暂不实现 task_summary_chunk（需 LLM 流式，见阶段 6 第二步）

对标 backend/src/agent.py 的 run_stream 事件序列。
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from deep_research.graph.state import TodoItem
from deep_research.streaming.schemas import (
    FinalReportEvent,
    SourcesEvent,
    StatusEvent,
    StreamEvent,
    StreamMeta,
    TaskStatusEvent,
    TodoListEvent,
    TodoTaskPayload,
)

logger = logging.getLogger(__name__)

# LangGraph 图中三个业务节点的名称，与 graph/builder.py 保持一致
_NODE_PLAN = "plan"
_NODE_RESEARCH = "research"
_NODE_REPORT = "report"


def format_sse_line(event: StreamEvent) -> str:
    """将 StreamEvent 序列化为 SSE 行：data: {json}\\n\\n"""
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def serialize_task(task: TodoItem, *, step: int | None = None) -> TodoTaskPayload:
    """单个 TodoItem → todo_list 中的任务字典"""
    task_id = int(task.get("id") or 0)
    payload: TodoTaskPayload = {
        "id": task_id,
        "title": str(task.get("title") or ""),
        "intent": str(task.get("intent") or ""),
        "query": str(task.get("query") or ""),
        "status": str(task.get("status") or "pending"),
        "summary": task.get("summary"),
        "sources_summary": task.get("sources_summary"),
        "note_id": task.get("note_id"),
        "note_path": task.get("note_path"),
        "stream_token": f"task_{task_id}",
    }
    if step is not None:
        # step 仅用于 mapper 内部，TodoTaskPayload 不含 step 字段
        pass
    return payload


def _task_stream_meta(task: TodoItem, step: int) -> StreamMeta:
    """task_status / sources 等事件共用的 task_id、step、stream_token。"""
    task_id = int(task.get("id") or step)
    return StreamMeta(
        task_id=task_id,
        step=step,
        stream_token=f"task_{task_id}",
    )


def events_from_plan_output(node_output: dict[str, Any]) -> list[StreamEvent]:
    """plan 节点完成 → todo_list。"""
    tasks = node_output.get("todo_items") or []
    serialized: list[TodoTaskPayload] = []
    for index, task in enumerate(tasks, start=1):
        item = serialize_task(task, step=index)
        if not item.get("status"):
            item["status"] = "pending"
        serialized.append(item)

    todo_event: TodoListEvent = {
        "type": "todo_list",
        "tasks": serialized,
        "step": 0,
    }
    status_event: StatusEvent = {
        "type": "status",
        "message": f"规划完成，共 {len(serialized)} 个研究任务",
        "step": 0,
    }
    return [status_event, todo_event]


def events_from_research_output(node_output: dict[str, Any]) -> list[StreamEvent]:
    """research 节点完成 → 每个 task 的 task_status + sources（MVP 批量推送）。"""
    events: list[StreamEvent] = []
    tasks: list[TodoItem] = node_output.get("todo_items") or []
    # web_research_results 仅包含 completed 任务的上下文，与 skipped 不对齐
    contexts: list[str] = node_output.get("web_research_results") or []
    context_index = 0

    for step, task in enumerate(tasks, start=1):
        meta = _task_stream_meta(task, step)
        title = str(task.get("title") or "")
        intent = str(task.get("intent") or "")

        in_progress = TaskStatusEvent(
            type="task_status",
            status="in_progress",
            title=title,
            intent=intent,
            **meta,
        )
        events.append(in_progress)

        status = str(task.get("status") or "skipped")
        if status == "completed":
            sources_summary = str(task.get("sources_summary") or "")
            raw_context = contexts[context_index] if context_index < len(contexts) else ""
            context_index += 1

            sources = SourcesEvent(
                type="sources",
                latest_sources=sources_summary,
                sources_summary=sources_summary,
                raw_context=raw_context,
                backend="tavily",
                **meta,
            )
            events.append(sources)

            completed = TaskStatusEvent(
                type="task_status",
                status="completed",
                title=title,
                intent=intent,
                summary=str(task.get("summary") or ""),
                sources_summary=sources_summary,
                **meta,
            )
            events.append(completed)
        else:
            skipped = TaskStatusEvent(
                type="task_status",
                status="skipped",
                title=title,
                intent=intent,
                **meta,
            )
            events.append(skipped)

    if tasks:
        events.append(
            {
                "type": "status",
                "message": "任务研究完成，正在撰写报告",
                "step": len(tasks) + 1,
            }
        )
    return events


def events_from_report_output(node_output: dict[str, Any]) -> list[StreamEvent]:
    """report 节点完成 → final_report。"""
    report = str(node_output.get("structured_report") or "")
    final: FinalReportEvent = {
        "type": "final_report",
        "report": report,
    }
    return [final]


def map_node_output(node_name: str, node_output: dict[str, Any]) -> list[StreamEvent]:
    """根据节点名将 LangGraph update 映射为 0~N 个 SSE 事件。"""
    if node_name == _NODE_PLAN:
        return events_from_plan_output(node_output)
    if node_name == _NODE_RESEARCH:
        return events_from_research_output(node_output)
    if node_name == _NODE_REPORT:
        return events_from_report_output(node_output)
    logger.debug("忽略未映射节点: %s", node_name)
    return []


async def iter_research_events(topic: str) -> AsyncIterator[str]:
    """主入口：运行 LangGraph 并逐步 yield SSE 文本行。

    事件顺序（MVP）：
        status(初始化) → [plan] → todo_list → [research] → 各 task 进度 → [report] → final_report → done
    异常时 yield error 并结束（不 yield done，与 frontend api.ts 行为一致）。
    """
    from deep_research.graph.builder import graph

    init_status: StatusEvent = {
        "type": "status",
        "message": "初始化研究流程",
    }
    yield format_sse_line(init_status)

    try:
        async for chunk in graph.astream(
            {"research_topic": topic},
            stream_mode="updates",
        ):
            # chunk 形如 {"plan": {"todo_items": [...]}}
            for node_name, node_output in chunk.items():
                if not isinstance(node_output, dict):
                    continue
                for event in map_node_output(node_name, node_output):
                    yield format_sse_line(event)
    except Exception as exc:
        logger.exception("流式研究失败 topic=%s", topic)
        yield format_sse_line({"type": "error", "detail": str(exc)})
        return

    yield format_sse_line({"type": "done"})
