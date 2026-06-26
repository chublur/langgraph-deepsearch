"""plan 节点测试。"""

from unittest.mock import MagicMock, patch

from deep_research.nodes.plan import TaskPlanList, plan_tasks


SAMPLE_STATE = {"research_topic": "黄金价格走势"}


class TestPlanTasksMocked:
    @patch("deep_research.nodes.plan.structured_llm")
    def test_plan_with_json_mode(self, mock_structured_llm: MagicMock) -> None:
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = TaskPlanList(
            tasks=[
                {
                    "title": "宏观背景",
                    "intent": "了解金价驱动因素",
                    "query": "gold price drivers 2025",
                }
            ]
        )
        mock_structured_llm.return_value = mock_llm

        result = plan_tasks(SAMPLE_STATE)

        assert len(result["todo_items"]) == 1
        assert result["todo_items"][0]["status"] == "pending"
        mock_structured_llm.assert_called_once()

    @patch("deep_research.nodes.plan.my_llm")
    @patch("deep_research.nodes.plan.structured_llm")
    def test_plan_fallback_json_parse(
        self,
        mock_structured_llm: MagicMock,
        mock_my_llm: MagicMock,
    ) -> None:
        mock_structured = MagicMock()
        mock_structured.invoke.side_effect = RuntimeError("json_mode unavailable")
        mock_structured_llm.return_value = mock_structured

        mock_plain = MagicMock()
        mock_response = MagicMock()
        mock_response.content = (
            '说明文字\n{"tasks": [{"title": "供需分析", "intent": "分析供需", "query": "gold supply demand"}]}'
        )
        mock_plain.invoke.return_value = mock_response
        mock_my_llm.return_value = mock_plain

        result = plan_tasks(SAMPLE_STATE)

        assert result["todo_items"][0]["title"] == "供需分析"
        mock_plain.invoke.assert_called_once()

    @patch("deep_research.nodes.plan.structured_llm")
    def test_plan_empty_tasks_uses_fallback(self, mock_structured_llm: MagicMock) -> None:
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = TaskPlanList(tasks=[])
        mock_structured_llm.return_value = mock_llm

        result = plan_tasks(SAMPLE_STATE)

        assert len(result["todo_items"]) == 1
        assert result["todo_items"][0]["title"] == "基础背景梳理"
