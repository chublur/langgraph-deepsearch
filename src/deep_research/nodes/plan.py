"""规划节点 — 将研究主题拆解为 todo_items。

对标 backend/src/services/planner.py。
DeepSeek 不支持 json_schema 结构化输出，使用 json_mode + JSON 文本解析兜底。
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from deep_research.graph.state import ResearchState
from deep_research.llm import my_llm, structured_llm
from deep_research.prompts import (
    get_current_date,
    todo_planner_instructions,
    todo_planner_system_prompt,
)
from deep_research.utils import extract_json_payload

logger = logging.getLogger(__name__)


class TaskPlan(BaseModel):
    title: str = Field(max_length=20)
    intent: str
    query: str


class TaskPlanList(BaseModel):
    tasks: list[TaskPlan]


def _parse_plan_result(raw: object) -> TaskPlanList:
    """将 LLM 结构化输出规范为 TaskPlanList。"""
    if isinstance(raw, TaskPlanList):
        return raw
    if isinstance(raw, dict):
        return TaskPlanList.model_validate(raw)
    raise TypeError(f"Expected TaskPlanList or dict, got {type(raw)}")


def _plan_messages(topic: str) -> list[BaseMessage]:
    prompt = todo_planner_instructions.format(
        current_date=get_current_date(),
        research_topic=topic,
    )
    return [
        SystemMessage(content=todo_planner_system_prompt.strip()),
        HumanMessage(content=prompt),
    ]


def _invoke_plan_llm(messages: list[BaseMessage]) -> TaskPlanList:
    """优先 json_mode 结构化输出；失败则回退到普通 invoke + JSON 解析。"""
    try:
        raw = structured_llm(TaskPlanList).invoke(messages)
        return _parse_plan_result(raw)
    except Exception as exc:
        logger.warning("json_mode 结构化规划失败，回退 JSON 解析: %s", exc)

    response = my_llm().invoke(messages)
    content = response.content
    text = content if isinstance(content, str) else str(content)
    payload = extract_json_payload(text)
    if isinstance(payload, dict) and isinstance(payload.get("tasks"), list):
        return TaskPlanList.model_validate(payload)
    raise ValueError("规划节点无法解析 LLM 返回的任务 JSON")


def _fallback_todo_items(topic: str) -> list[dict[str, Any]]:
    return [
        {
            "id": 1,
            "title": "基础背景梳理",
            "intent": "收集主题的核心背景与最新动态",
            "query": f"{topic} 最新进展" if topic else "基础背景梳理",
            "status": "pending",
        }
    ]


def plan_tasks(state: ResearchState) -> dict[str, Any]:
    topic = state.get("research_topic") or ""
    result = _invoke_plan_llm(_plan_messages(topic))

    todo_items = [
        {
            "id": i,
            "title": t.title,
            "intent": t.intent,
            "query": t.query,
            "status": "pending",
        }
        for i, t in enumerate(result.tasks, start=1)
    ]
    if not todo_items:
        todo_items = _fallback_todo_items(topic)

    return {"todo_items": todo_items}
