"""Tests for the generate_report LangGraph node."""

# uv run pytest tests/test_report.py::TestGenerateReportMocked -v -m "not integration"
# uv run pytest tests/test_report.py -v

from __future__ import annotations

import json
import os
from copy import deepcopy
from unittest.mock import MagicMock, patch

import pytest

from deep_research.graph.nodes.report import generate_report
from deep_research.nodes.report import _build_report_prompt, splice_task_info

MOCK_REPORT = """## 背景概览

LangGraph 用于构建有状态 Agent 工作流。

## 核心洞见

1. StateGraph 管理节点间状态传递。

## 证据与数据

- 官方文档说明其适用于多步骤编排。

## 风险与挑战

- 学习曲线较陡。

## 参考来源

- 任务 1：LangGraph 官方文档
"""

SAMPLE_STATE = {
    "research_topic": "LangGraph 入门",
    "todo_items": [
        {
            "id": 1,
            "title": "框架概览",
            "intent": "了解 LangGraph 核心概念",
            "query": "LangGraph StateGraph",
            "status": "completed",
            "summary": "- LangGraph 适合多步骤 Agent 编排",
            "sources_summary": "* LangGraph 官方文档 : https://example.com/langgraph",
        },
        {
            "id": 2,
            "title": "空总结任务",
            "intent": "测试兜底文案",
            "query": "empty",
            "status": "skipped",
        },
    ],
}


def _print_report_output(result: dict) -> None:
    print("\n" + "=" * 60)
    print("generate_report result:")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("=" * 60 + "\n")


class TestSpliceTaskInfo:
    def test_includes_research_topic_in_prompt(self) -> None:
        prompt = _build_report_prompt(deepcopy(SAMPLE_STATE))
        assert "研究主题：LangGraph 入门" in prompt
        assert "任务 1: 框架概览" in prompt

    def test_empty_summary_and_sources_use_fallback(self) -> None:
        block = splice_task_info(
            {
                "todo_items": [
                    {
                        "id": 2,
                        "title": "空总结任务",
                        "intent": "测试",
                        "query": "q",
                        "status": "skipped",
                    }
                ]
            }
        )
        assert "暂无可用信息" in block
        assert "暂无来源" in block


class TestGenerateReportMocked:
    @patch("deep_research.nodes.report.my_llm")
    def test_generate_report_returns_structured_report(self, mock_my_llm: MagicMock) -> None:
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = MOCK_REPORT
        mock_llm.invoke.return_value = mock_response
        mock_my_llm.return_value = mock_llm

        result = generate_report(deepcopy(SAMPLE_STATE))

        assert result["structured_report"].strip() == MOCK_REPORT.strip()
        mock_llm.invoke.assert_called_once()
        messages = mock_llm.invoke.call_args[0][0]
        human_content = messages[1].content
        assert "研究主题：LangGraph 入门" in human_content
        assert "框架概览" in human_content
        assert "暂无可用信息" in human_content

        _print_report_output(result)

    @patch("deep_research.nodes.report.my_llm")
    def test_strip_tool_calls_from_report(self, mock_my_llm: MagicMock) -> None:
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = (
            "## 背景概览\n正文\n"
            '[TOOL_CALL:note:{"action":"read","note_id":"x"}]\n'
            "## 核心洞见\n- 结论"
        )
        mock_llm.invoke.return_value = mock_response
        mock_my_llm.return_value = mock_llm

        result = generate_report(deepcopy(SAMPLE_STATE))

        assert "[TOOL_CALL:" not in result["structured_report"]
        assert "背景概览" in result["structured_report"]

    @patch("deep_research.nodes.report.my_llm")
    def test_empty_llm_output_returns_fallback(self, mock_my_llm: MagicMock) -> None:
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "   "
        mock_llm.invoke.return_value = mock_response
        mock_my_llm.return_value = mock_llm

        result = generate_report(deepcopy(SAMPLE_STATE))

        assert result["structured_report"] == "报告生成失败，请检查输入。"


@pytest.mark.integration
@pytest.mark.skipif(
    not os.getenv("LLM_API_KEY"),
    reason="需要 LLM_API_KEY",
)
class TestGenerateReportLive:
    def test_generate_report_end_to_end(self) -> None:
        result = generate_report(deepcopy(SAMPLE_STATE))

        report = result.get("structured_report", "")
        assert report
        assert len(report) > 100
        for section in ("背景", "洞见", "证据", "风险", "参考"):
            assert section in report

        _print_report_output(result)
