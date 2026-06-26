"""LangSmith 可观测性 — 在应用启动时将配置写入环境变量。

LangChain / LangGraph 会自动读取 LANGCHAIN_TRACING_V2、LANGSMITH_* 并上报 trace。
文档：https://docs.smith.langchain.com/
"""

from __future__ import annotations

import logging
import os

from deep_research.config import Settings, get_settings

logger = logging.getLogger(__name__)


def setup_langsmith(settings: Settings | None = None) -> bool:
    """根据 .env 启用 LangSmith tracing，返回是否已开启。"""
    cfg = settings or get_settings()
    if not cfg.langsmith_tracing:
        return False

    if not cfg.langsmith_api_key:
        logger.warning("LANGSMITH_TRACING=true 但未配置 LANGSMITH_API_KEY，已跳过 tracing")
        return False

    # LangChain 生态标准环境变量
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = cfg.langsmith_api_key
    os.environ["LANGSMITH_PROJECT"] = cfg.langsmith_project

    if cfg.langsmith_endpoint:
        os.environ["LANGSMITH_ENDPOINT"] = cfg.langsmith_endpoint

    logger.info(
        "LangSmith tracing 已启用: project=%s endpoint=%s",
        cfg.langsmith_project,
        cfg.langsmith_endpoint or "https://api.smith.langchain.com",
    )
    return True
