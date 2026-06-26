"""Tests for Tavily search tools."""
# mock 数据
# uv run pytest tests/test_search.py::TestDispatchSearchMocked::test_given_query_returns_structured_results -s -v

# 真实 Tavily 结果
# uv run pytest tests/test_search.py::TestDispatchSearchLive::test_live_search_returns_results -s -v

# 全部测试并打印
# uv run pytest tests/test_search.py -s -v

from __future__ import annotations

import json
import os
from unittest.mock import MagicMock, patch

import pytest

from deep_research.tools.search import dispatch_search, prepare_research_context
from deep_research.tools.web_search import TavilySearchTool

# 模拟 Tavily 返回的结构化 payload
MOCK_TAVILY_PAYLOAD = {
    "results": [
        {
            "title": "LangGraph 官方文档",
            "url": "https://example.com/langgraph",
            "content": "LangGraph 是用于构建有状态 Agent 工作流的框架。",
            "raw_content": None,
            "score": 0.95,
        },
        {
            "title": "LangGraph 教程",
            "url": "https://example.com/tutorial",
            "content": "通过 StateGraph 定义节点与边。",
            "raw_content": None,
            "score": 0.88,
        },
    ],
    "backend": "tavily",
    "answer": "LangGraph 是基于图结构编排 Agent 工作流的框架。",
    "notices": [],
    "query": "LangGraph tutorial",
}


def _print_search_output(
    query: str,
    payload: dict,
    notices: list[str],
    answer_text: str | None,
    backend: str,
    *,
    sources_summary: str | None = None,
    context_preview_chars: int = 500,
) -> None:
    """打印结构化搜索结果，便于肉眼检查。需 pytest -s 才能在终端看到输出。"""
    print("\n" + "=" * 60)
    print(f"Query: {query}")
    print(f"Backend: {backend}")
    print(f"Notices: {notices}")
    print(f"Answer: {answer_text}")
    print(f"Results count: {len(payload.get('results', []))}")
    print("-" * 60)
    print("Payload (JSON):")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if sources_summary is not None:
        print("-" * 60)
        print("Sources summary:")
        print(sources_summary)
        if context_preview_chars > 0:
            _, context = prepare_research_context(payload, answer_text)
            preview = context[:context_preview_chars]
            suffix = "..." if len(context) > context_preview_chars else ""
            print("-" * 60)
            print(f"Context preview ({context_preview_chars} chars):")
            print(preview + suffix)
    print("=" * 60 + "\n")


class TestDispatchSearchMocked:
    """单元测试：mock Tavily，不消耗 API 额度。"""

    @patch("deep_research.tools.search._tavily_search")
    def test_given_query_returns_structured_results(self, mock_search: MagicMock) -> None:
        mock_search.run.return_value = MOCK_TAVILY_PAYLOAD

        payload, notices, answer_text, backend = dispatch_search("LangGraph tutorial", loop_count=0)

        assert backend == "tavily"
        assert payload is not None
        assert isinstance(payload["results"], list)
        assert len(payload["results"]) >= 1

        first = payload["results"][0]
        assert "title" in first
        assert "url" in first
        assert "content" in first
        assert first["url"].startswith("http")

        assert answer_text == MOCK_TAVILY_PAYLOAD["answer"]
        assert notices == []
        mock_search.run.assert_called_once()

        _print_search_output(
            "LangGraph tutorial",
            payload,
            notices,
            answer_text,
            backend,
            sources_summary=prepare_research_context(payload, answer_text)[0],
        )

    @patch("deep_research.tools.search._tavily_search")
    def test_missing_api_key_returns_empty_results_with_notice(self, mock_search: MagicMock) -> None:
        mock_search.run.side_effect = ValueError("TAVILY_API_KEY 未设置，请在 .env 中配置")

        payload, notices, answer_text, backend = dispatch_search("任意查询", loop_count=0)

        assert backend == "tavily"
        assert payload["results"] == []
        assert answer_text is None
        assert len(notices) == 1
        assert "TAVILY_API_KEY" in notices[0]


class TestTavilySearchToolMocked:
    """直接测试 TavilySearchTool.run 的结构化输出。"""

    def test_run_normalizes_tavily_response(self) -> None:
        tool = TavilySearchTool()
        mock_client = MagicMock()
        mock_client.search.return_value = {
            "query": "test",
            "answer": "direct answer",
            "results": [
                {"title": "A", "url": "https://a.com", "content": "body a", "score": 0.9},
            ],
        }

        with patch.object(tool, "_get_client", return_value=mock_client):
            payload = tool.run("test query", fetch_full_page=False)

        assert payload["backend"] == "tavily"
        assert payload["answer"] == "direct answer"
        assert len(payload["results"]) == 1
        assert payload["results"][0]["url"] == "https://a.com"


class TestPrepareResearchContext:
    def test_formats_sources_and_context(self) -> None:
        payload = MOCK_TAVILY_PAYLOAD
        sources_summary, context = prepare_research_context(payload, payload["answer"])

        assert "LangGraph 官方文档" in sources_summary
        assert "https://example.com/langgraph" in sources_summary
        assert "AI直接答案" in context
        assert "信息来源:" in context


@pytest.mark.integration
@pytest.mark.skipif(
    not os.getenv("TAVILY_API_KEY"),
    reason="需要 TAVILY_API_KEY 环境变量，集成测试跳过",
)
class TestDispatchSearchLive:
    """集成测试：真实调用 Tavily API。"""

    def test_live_search_returns_results(self) -> None:
        payload, notices, answer_text, backend = dispatch_search(
            "LangGraph StateGraph 是什么",
            loop_count=0,
        )

        assert backend == "tavily"
        assert isinstance(payload, dict)
        assert "results" in payload
        # 正常网络下应有结果；若 Tavily 无匹配则 results 为空但结构仍正确
        for item in payload["results"]:
            assert item.get("url")
            assert item.get("title") is not None
            assert item.get("content") is not None

        sources_summary, context = prepare_research_context(payload, answer_text)
        if payload["results"]:
            assert sources_summary.strip()
            assert context.strip()

        _print_search_output(
            "LangGraph StateGraph 是什么",
            payload,
            notices,
            answer_text,
            backend,
            sources_summary=sources_summary,
        )
