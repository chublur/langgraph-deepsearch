"""streaming/mapper.py 单元测试（Mock graph.astream，无需 API Key）。"""

# uv run pytest tests/test_stream_mapper.py -v

from __future__ import annotations

import json
from typing import Any

import pytest

from deep_research.streaming.mapper import (
    events_from_plan_output,
    events_from_research_output,
    events_from_report_output,
    format_sse_line,
    map_node_output,
)

SAMPLE_TASKS = [
    {
        "id": 1,
        "title": "框架概览",
        "intent": "了解 LangGraph",
        "query": "LangGraph",
        "status": "completed",
        "summary": "- 要点一",
        "sources_summary": "* 文档 : https://example.com",
    },
    {
        "id": 2,
        "title": "空结果",
        "intent": "测试跳过",
        "query": "empty",
        "status": "skipped",
    },
]


class TestFormatSseLine:
    def test_sse_format(self) -> None:
        line = format_sse_line({"type": "done"})
        assert line.startswith("data: ")
        assert line.endswith("\n\n")
        payload = json.loads(line.removeprefix("data: ").strip())
        assert payload["type"] == "done"


class TestPlanEvents:
    def test_todo_list_contains_tasks(self) -> None:
        events = events_from_plan_output({"todo_items": SAMPLE_TASKS[:1]})
        types = [e["type"] for e in events]
        assert "status" in types
        assert "todo_list" in types
        todo = next(e for e in events if e["type"] == "todo_list")
        assert len(todo["tasks"]) == 1
        assert todo["tasks"][0]["stream_token"] == "task_1"


class TestResearchEvents:
    def test_completed_and_skipped_tasks(self) -> None:
        events = events_from_research_output(
            {
                "todo_items": SAMPLE_TASKS,
                "web_research_results": ["raw context for task 1"],
            }
        )
        types = [e["type"] for e in events]

        # task1: in_progress, sources, completed
        assert types.count("task_status") == 4  # 2 tasks × (in_progress + final status)
        assert types.count("sources") == 1

        completed = [e for e in events if e.get("type") == "task_status" and e.get("status") == "completed"]
        assert len(completed) == 1
        assert completed[0]["summary"] == "- 要点一"

        skipped = [e for e in events if e.get("type") == "task_status" and e.get("status") == "skipped"]
        assert len(skipped) == 1


class TestReportEvents:
    def test_final_report(self) -> None:
        events = events_from_report_output({"structured_report": "## 报告\n正文"})
        assert len(events) == 1
        assert events[0]["type"] == "final_report"
        assert "报告" in events[0]["report"]


class TestMapNodeOutput:
    def test_unknown_node_returns_empty(self) -> None:
        assert map_node_output("__start__", {}) == []


@pytest.mark.asyncio
async def test_iter_research_events_integration_mock() -> None:
    """Mock graph.astream，验证 iter_research_events 完整 SSE 序列。"""
    from unittest.mock import patch

    from deep_research.streaming.mapper import iter_research_events

    async def fake_astream(
        _input: dict[str, Any],
        *,
        stream_mode: str,
    ):
        assert stream_mode == "updates"
        yield {
            "plan": {
                "todo_items": [
                    {
                        "id": 1,
                        "title": "T1",
                        "intent": "I1",
                        "query": "Q1",
                        "status": "pending",
                    }
                ]
            }
        }
        yield {
            "research": {
                "todo_items": [
                    {
                        "id": 1,
                        "title": "T1",
                        "intent": "I1",
                        "query": "Q1",
                        "status": "completed",
                        "summary": "总结",
                        "sources_summary": "* src : http://x",
                    }
                ],
                "web_research_results": ["ctx"],
            }
        }
        yield {"report": {"structured_report": "# 报告"}}

    with patch("deep_research.graph.builder.graph") as mock_graph:
        mock_graph.astream = fake_astream
        lines: list[str] = []
        async for line in iter_research_events("测试主题"):
            lines.append(line)

    payloads = [json.loads(line.removeprefix("data: ").strip()) for line in lines]
    event_types = [p["type"] for p in payloads]

    assert event_types[0] == "status"
    assert "todo_list" in event_types
    assert "sources" in event_types
    assert "final_report" in event_types
    assert event_types[-1] == "done"
