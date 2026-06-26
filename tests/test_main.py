"""POST /research 与 POST /research/stream API 测试。"""

# 仅 mock 测试（无需 API Key）：
#   uv run pytest tests/test_main.py -v -m "not integration"
# 端到端集成（需 .env 中 TAVILY_API_KEY + LLM_API_KEY）：
#   uv run pytest tests/test_main.py -v -m integration

from __future__ import annotations

import json
import os
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from deep_research.main import app, create_app

# mock graph.invoke 返回值，模拟完整流水线输出
MOCK_GRAPH_RESULT = {
    "research_topic": "LangGraph 入门",
    "structured_report": "## 背景概览\n\n测试报告正文。",
    "todo_items": [
        {
            "id": 1,
            "title": "框架概览",
            "intent": "了解核心概念",
            "query": "LangGraph",
            "status": "completed",
            "summary": "- 要点一",
            "sources_summary": "* 官方文档 : https://example.com",
        }
    ],
}


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


class TestResearchEndpointMocked:
    """Mock LangGraph，只测 HTTP 层逻辑。"""

    @patch("deep_research.graph.builder.graph")
    def test_post_research_returns_report_and_tasks(
        self,
        mock_graph,
        client: TestClient,
    ) -> None:
        mock_graph.invoke.return_value = MOCK_GRAPH_RESULT

        with patch("deep_research.main._validate_runtime_config"):
            response = client.post("/research", json={"topic": "LangGraph 入门"})

        assert response.status_code == 200
        data = response.json()
        assert data["report_markdown"] == MOCK_GRAPH_RESULT["structured_report"]
        assert len(data["todo_items"]) == 1
        assert data["todo_items"][0]["status"] == "completed"
        mock_graph.invoke.assert_called_once_with({"research_topic": "LangGraph 入门"})

    def test_post_research_rejects_empty_topic(self, client: TestClient) -> None:
        """空 topic 应被 Pydantic 校验拦截，返回 422。"""
        response = client.post("/research", json={"topic": ""})
        assert response.status_code == 422

    @patch("deep_research.graph.builder.graph")
    def test_post_research_missing_api_key_returns_400(
        self,
        mock_graph,
        client: TestClient,
    ) -> None:
        """缺少 API Key 时不应调用 graph，直接返回 400。"""
        mock_graph.invoke.return_value = MOCK_GRAPH_RESULT

        with patch(
            "deep_research.main._validate_runtime_config",
            side_effect=ValueError("LLM_API_KEY 未配置，请检查 deep_research/.env"),
        ):
            response = client.post("/research", json={"topic": "测试主题"})

        assert response.status_code == 400
        assert "LLM_API_KEY" in response.json()["detail"]
        mock_graph.invoke.assert_not_called()


class TestResearchStreamEndpointMocked:
    """Mock iter_research_events，验证 SSE 接口。"""

    def test_post_research_stream_returns_sse(self, client: TestClient) -> None:
        async def fake_iter(_topic: str):
            yield 'data: {"type":"status","message":"初始化研究流程"}\n\n'
            yield 'data: {"type":"todo_list","tasks":[],"step":0}\n\n'
            yield 'data: {"type":"final_report","report":"# 报告"}\n\n'
            yield 'data: {"type":"done"}\n\n'

        with patch("deep_research.main._validate_runtime_config"):
            with patch(
                "deep_research.streaming.mapper.iter_research_events",
                fake_iter,
            ):
                response = client.post("/research/stream", json={"topic": "测试主题"})

        assert response.status_code == 200
        assert "text/event-stream" in response.headers.get("content-type", "")

        events = _parse_sse_response(response.text)
        types = [e["type"] for e in events]
        assert types[0] == "status"
        assert "todo_list" in types
        assert "final_report" in types
        assert types[-1] == "done"

    def test_post_research_stream_missing_api_key_returns_400(self, client: TestClient) -> None:
        with patch(
            "deep_research.main._validate_runtime_config",
            side_effect=ValueError("TAVILY_API_KEY 未配置，请检查 deep_research/.env"),
        ):
            response = client.post("/research/stream", json={"topic": "测试主题"})

        assert response.status_code == 400
        assert "TAVILY_API_KEY" in response.json()["detail"]


def _parse_sse_response(text: str) -> list[dict]:
    """解析 TestClient 返回的 SSE 正文为 JSON 列表。"""
    events: list[dict] = []
    for block in text.split("\n\n"):
        block = block.strip()
        if block.startswith("data:"):
            payload = block.removeprefix("data:").strip()
            if payload:
                events.append(json.loads(payload))
    return events


class TestHealthEndpoint:
    def test_healthz(self, client: TestClient) -> None:
        response = client.get("/healthz")
        assert response.status_code == 200
        assert response.json()["engine"] == "langgraph"


@pytest.mark.integration
@pytest.mark.skipif(
    not os.getenv("TAVILY_API_KEY") or not os.getenv("LLM_API_KEY"),
    reason="需要 TAVILY_API_KEY 与 LLM_API_KEY",
)
class TestResearchEndpointLive:
    """真实调用 plan → research → report 全链路。"""

    def test_post_research_end_to_end(self) -> None:
        client = TestClient(app)
        response = client.post(
            "/research",
            json={"topic": "LangGraph 是什么，一句话概括"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["report_markdown"]
        assert len(data["report_markdown"]) > 50
        assert data["todo_items"]
        assert any(item.get("status") == "completed" for item in data["todo_items"])
