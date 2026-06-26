"""LLM 工厂 — 支持云端 OpenAI 兼容 API 与本地 Ollama。"""

from __future__ import annotations

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr

from deep_research.config import get_settings


def my_llm() -> ChatOpenAI:
    """创建 ChatOpenAI 实例。

    - LLM_PROVIDER=custom：DeepSeek / OpenAI / DashScope 等
    - LLM_PROVIDER=ollama：本地 Ollama（base_url 自动补 /v1）
    """
    settings = get_settings()
    return ChatOpenAI(
        model=settings.llm_model_id,
        api_key=SecretStr(settings.resolved_llm_api_key()),
        base_url=settings.resolved_llm_base_url(),
        temperature=settings.llm_temperature,
    )


def structured_llm(schema: type[BaseModel]):
    """结构化输出 LLM。

    云端 DeepSeek 不支持 json_schema，统一 json_mode + plan 节点 JSON 解析兜底。
    本地 Ollama 小模型若 json_mode 不稳定，同样会走兜底逻辑。
    """
    return my_llm().with_structured_output(schema, method="json_mode")
