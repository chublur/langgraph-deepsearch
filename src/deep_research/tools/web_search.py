"""Tavily-only web search — structured payload for the research pipeline."""

from __future__ import annotations

from typing import Any

from loguru import logger
from tavily import TavilyClient

from deep_research.config import Settings, get_settings

BACKEND_LABEL = "tavily"
DEFAULT_MAX_RESULTS = 5


class TavilySearchTool:
    """执行Tavily搜索并返回结构化结果的工具。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._client: TavilyClient | None = None

    def _get_client(self) -> TavilyClient:
        api_key = self._settings.tavily_api_key
        if not api_key:
            raise ValueError("TAVILY_API_KEY 未设置，请在 .env 中配置")
        if self._client is None:
            self._client = TavilyClient(api_key=api_key)
        return self._client

    def run(
        self,
        query: str,
        *,
        loop_count: int = 0,
        max_results: int = DEFAULT_MAX_RESULTS,
        fetch_full_page: bool | None = None,
    ) -> dict[str, Any]:
        """执行Tavily搜索并返回结构化结果的工具。"""
        del loop_count  # reserved for future rate-limit / retry logic

        if not query.strip():
            return {
                "results": [],
                "backend": BACKEND_LABEL,
                "answer": None,
                "notices": ["搜索查询不能为空"],
            }

        fetch_full = (
            self._settings.fetch_full_page if fetch_full_page is None else fetch_full_page
        )

        try:
            client = self._get_client()
            response = client.search(
                query=query.strip(),
                search_depth="advanced" if fetch_full else "basic",
                max_results=max_results,
                include_answer=True,
                include_raw_content=fetch_full,
            )
        except Exception as exc:
            logger.exception("Tavily 搜索失败: {}", exc)
            raise

        results = [
            {
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "content": item.get("content", ""),
                "raw_content": item.get("raw_content") if fetch_full else None,
                "score": item.get("score"),
            }
            for item in response.get("results", [])
            if item.get("url")
        ]

        notices: list[str] = []
        if not results:
            notices.append(f"Tavily 未找到与「{query}」相关的结果")

        payload: dict[str, Any] = {
            "results": results,
            "backend": BACKEND_LABEL,
            "answer": response.get("answer"),
            "notices": notices,
            "query": response.get("query", query),
        }

        logger.info(
            "Tavily search query={} results={} has_answer={}",
            query,
            len(results),
            bool(payload.get("answer")),
        )
        return payload
