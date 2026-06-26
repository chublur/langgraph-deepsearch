"""Tests for the research_task LangGraph node."""

# uv run pytest tests/test_research.py::TestResearchTaskMocked::test_single_task_completes_with_summary -s -v
# # 真实端到端（需 .env 里 TAVILY_API_KEY + LLM_API_KEY）
# uv run pytest tests/test_research.py -v
# 顺带修复的 bug
# research.py：updates["todo_items"] 未初始化会报错 → 已删除，只通过 return 返回 todo_items
# 补上 web_research_results.append(context) 和 task["status"] = "completed"
# graph/state.py：移除未导入 BaseModel 的 TaskSummary 类
# graph/nodes/research.py：改为 re-export 真实实现
# 3 passed（mock 测试全部通过）。

# from __future__ import annotations

import json
import os
from copy import deepcopy
from unittest.mock import MagicMock, patch

import pytest

from deep_research.nodes.research import research_task, summarize_one_task

MOCK_SEARCH_PAYLOAD = {
    "results": [
        {
            "title": "LangGraph 官方文档",
            "url": "https://example.com/langgraph",
            "content": "LangGraph 用于构建有状态 Agent 工作流。",
            "raw_content": None,
            "score": 0.95,
        }
    ],
    "backend": "tavily",
    "answer": "LangGraph 是基于图的工作流框架。",
    "notices": [],
    "query": "LangGraph tutorial",
}

MOCK_SUMMARY = """## 任务总结

- LangGraph 适合多步骤 Agent 编排
- 通过 StateGraph 管理状态
"""

SAMPLE_STATE = {
    "research_topic": "LangGraph 入门",
    "research_loop_count": 0,
    "todo_items": [
        {
            "id": 1,
            "title": "框架概览",
            "intent": "了解 LangGraph 核心概念",
            "query": "LangGraph StateGraph",
            "status": "pending",
        }
    ],
}


def _print_research_output(result: dict) -> None:
    """打印 research 节点返回，便于 -s 模式下肉眼检查。"""
    print("\n" + "=" * 60)
    print("research_task result:")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("=" * 60 + "\n")


class TestResearchTaskMocked:
    """Mock 搜索与 LLM，验证 research 节点逻辑。"""

    @patch("deep_research.nodes.research.summarize_one_task")
    @patch("deep_research.nodes.research.dispatch_search")
    def test_single_task_completes_with_summary(
        self,
        mock_dispatch: MagicMock,
        mock_summarize: MagicMock,
    ) -> None:
        mock_dispatch.return_value = (
            MOCK_SEARCH_PAYLOAD,
            [],
            MOCK_SEARCH_PAYLOAD["answer"],
            "tavily",
        )
        mock_summarize.return_value = MOCK_SUMMARY

        result = research_task(deepcopy(SAMPLE_STATE))

        assert result["research_loop_count"] == 1
        assert len(result["web_research_results"]) == 1
        assert len(result["sources_gathered"]) == 1
        assert len(result["todo_items"]) == 1

        task = result["todo_items"][0]
        assert task["status"] == "completed"
        assert task["summary"] == MOCK_SUMMARY
        assert task["sources_summary"]
        mock_dispatch.assert_called_once_with("LangGraph StateGraph", 0)
        mock_summarize.assert_called_once()

        _print_research_output(result)

    @patch("deep_research.nodes.research.summarize_one_task")
    @patch("deep_research.nodes.research.dispatch_search")
    def test_task_skipped_when_no_search_results(
        self,
        mock_dispatch: MagicMock,
        mock_summarize: MagicMock,
    ) -> None:
        mock_dispatch.return_value = (
            {"results": [], "backend": "tavily", "answer": None, "notices": ["无结果"]},
            ["无结果"],
            None,
            "tavily",
        )

        result = research_task(deepcopy(SAMPLE_STATE))

        assert result["research_loop_count"] == 0
        assert result["web_research_results"] == []
        assert result["todo_items"][0]["status"] == "skipped"
        assert result["todo_items"][0].get("summary") is None
        mock_summarize.assert_not_called()

    @patch("deep_research.nodes.research.summarize_one_task")
    @patch("deep_research.nodes.research.dispatch_search")
    def test_multiple_tasks_mixed_completed_and_skipped(
        self,
        mock_dispatch: MagicMock,
        mock_summarize: MagicMock,
    ) -> None:
        mock_summarize.return_value = MOCK_SUMMARY
        mock_dispatch.side_effect = [
            (MOCK_SEARCH_PAYLOAD, [], MOCK_SEARCH_PAYLOAD["answer"], "tavily"),
            ({"results": [], "backend": "tavily", "answer": None, "notices": []}, [], None, "tavily"),
        ]

        state = deepcopy(SAMPLE_STATE)
        state["todo_items"] = [
                SAMPLE_STATE["todo_items"][0],
                {
                    "id": 2,
                    "title": "空任务",
                    "intent": "测试跳过",
                    "query": "empty query xyz",
                    "status": "pending",
                },
            ]

        result = research_task(state)

        assert result["research_loop_count"] == 1
        assert result["todo_items"][0]["status"] == "completed"
        assert result["todo_items"][1]["status"] == "skipped"
        assert mock_summarize.call_count == 1


@pytest.mark.integration
@pytest.mark.skipif(
    not os.getenv("TAVILY_API_KEY") or not os.getenv("LLM_API_KEY"),
    reason="需要 TAVILY_API_KEY 与 LLM_API_KEY",
)
class TestResearchTaskLive:
    """集成测试：真实搜索 + 真实 LLM 总结。"""

    def test_research_task_end_to_end(self) -> None:
        state = {
            "research_topic": "LangGraph 是什么",
            "research_loop_count": 0,
            "todo_items": [
                {
                    "id": 1,
                    "title": "LangGraph 简介",
                    "intent": "了解 LangGraph 基本用途",
                    "query": "LangGraph workflow framework",
                    "status": "pending",
                }
            ],
        }

        result = research_task(state)

        task = result["todo_items"][0]
        assert task["status"] == "completed"
        assert task.get("summary")
        assert "任务总结" in task["summary"] or len(task["summary"]) > 20
        assert result["research_loop_count"] == 1

        _print_research_output(result)
