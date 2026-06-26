"""Application settings loaded from environment variables."""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# deep_research/.env
_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(_ENV_PATH)


class LLMProvider(str, Enum):
    """LLM 接入方式。"""

    CUSTOM = "custom"  # OpenAI 兼容云端 API（DeepSeek / OpenAI / DashScope 等）
    OLLAMA = "ollama"  # 本地 Ollama（Docker 或本机）


class SearchAPI(str, Enum):
    TAVILY = "tavily"
    DUCKDUCKGO = "duckduckgo"
    PERPLEXITY = "perplexity"


class Settings(BaseSettings):
    """Runtime configuration for the LangGraph deep research app."""

    model_config = SettingsConfigDict(
        env_file=str(_ENV_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: LLMProvider = Field(default=LLMProvider.CUSTOM, alias="LLM_PROVIDER")
    llm_model_id: str = Field(default="deepseek-chat", alias="LLM_MODEL_ID")
    llm_api_key: str | None = Field(default=None, alias="LLM_API_KEY")
    llm_base_url: str | None = Field(default=None, alias="LLM_BASE_URL")
    llm_temperature: float = Field(default=0.0, alias="LLM_TEMPERATURE")

    # Ollama：裸地址 http://host:11434，OpenAI 兼容层在 /v1
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")

    search_api: SearchAPI = Field(default=SearchAPI.TAVILY, alias="SEARCH_API")
    tavily_api_key: str | None = Field(default=None, alias="TAVILY_API_KEY")

    max_web_research_loops: int = Field(default=3, alias="MAX_WEB_RESEARCH_LOOPS")
    fetch_full_page: bool = Field(default=True, alias="FETCH_FULL_PAGE")
    enable_notes: bool = Field(default=True, alias="ENABLE_NOTES")
    notes_workspace: str = Field(default="./notes", alias="NOTES_WORKSPACE")

    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8001, alias="PORT")
    cors_origins: str = Field(
        default=(
            "http://localhost:5173,http://localhost:5174,"
            "http://127.0.0.1:5173,http://127.0.0.1:5174,"
            "http://localhost:3000"
        ),
        alias="CORS_ORIGINS",
    )

    # LangSmith 可观测（可选）
    langsmith_tracing: bool = Field(default=False, alias="LANGSMITH_TRACING")
    langsmith_api_key: str | None = Field(default=None, alias="LANGSMITH_API_KEY")
    langsmith_project: str = Field(
        default="deep-research-langgraph",
        alias="LANGSMITH_PROJECT",
    )
    langsmith_endpoint: str | None = Field(default=None, alias="LANGSMITH_ENDPOINT")

    def is_ollama(self) -> bool:
        return self.llm_provider == LLMProvider.OLLAMA

    def resolved_llm_base_url(self) -> str | None:
        """返回 ChatOpenAI 使用的 base_url。"""
        if self.is_ollama():
            return f"{self.ollama_base_url.rstrip('/')}/v1"
        return self.llm_base_url

    def resolved_llm_api_key(self) -> str:
        """Ollama 无需真实 Key，固定占位；云端使用 LLM_API_KEY。"""
        if self.is_ollama():
            return "ollama"
        return self.llm_api_key or ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
