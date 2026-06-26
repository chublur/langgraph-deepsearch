# deep_research/tests/test_config_observability.py
"""config / LangSmith / Ollama 配置测试。"""

from unittest.mock import patch

import pytest

from deep_research.config import LLMProvider, Settings
from deep_research.observability import setup_langsmith


class TestOllamaSettings:
    def test_ollama_resolves_openai_compatible_url(self) -> None:
        s = Settings(
            LLM_PROVIDER="ollama",
            OLLAMA_BASE_URL="http://localhost:11434",
            LLM_MODEL_ID="qwen2.5:7b",
        )
        assert s.is_ollama()
        assert s.resolved_llm_base_url() == "http://localhost:11434/v1"
        assert s.resolved_llm_api_key() == "ollama"

    def test_docker_ollama_host(self) -> None:
        s = Settings(
            LLM_PROVIDER="ollama",
            OLLAMA_BASE_URL="http://ollama:11434",
        )
        assert s.resolved_llm_base_url() == "http://ollama:11434/v1"


class TestLangSmithSetup:
    def test_disabled_when_tracing_false(self) -> None:
        s = Settings(LANGSMITH_TRACING=False, LANGSMITH_API_KEY="key")
        with patch.dict("os.environ", {}, clear=False):
            assert setup_langsmith(s) is False

    def test_enabled_sets_env_vars(self) -> None:
        s = Settings(
            LANGSMITH_TRACING=True,
            LANGSMITH_API_KEY="test-key",
            LANGSMITH_PROJECT="my-project",
        )
        with patch.dict("os.environ", {}, clear=True):
            assert setup_langsmith(s) is True
            import os

            assert os.environ["LANGCHAIN_TRACING_V2"] == "true"
            assert os.environ["LANGSMITH_API_KEY"] == "test-key"
            assert os.environ["LANGSMITH_PROJECT"] == "my-project"

    def test_missing_api_key_when_tracing_on(self) -> None:
        s = Settings(LANGSMITH_TRACING=True, LANGSMITH_API_KEY=None)
        assert setup_langsmith(s) is False
