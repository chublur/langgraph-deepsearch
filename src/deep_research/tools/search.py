from __future__ import annotations
from typing import Any, Optional
from loguru import logger
from deep_research.config import get_settings
from deep_research.tools.web_search import DEFAULT_MAX_RESULTS, TavilySearchTool
from deep_research.utils import deduplicate_and_format_sources, format_sources

MAX_TOKENS_PER_SOURCE = 2000
_tavily_search = TavilySearchTool()


def dispatch_search(
    query: str,
    loop_count: int,
) -> tuple[dict[str, Any], list[str], Optional[str], str]:
    """执行Tavily搜索并规范化响应负载。"""

    settings = get_settings()
    try:
        payload = _tavily_search.run(
            query,
            loop_count=loop_count,
            max_results=DEFAULT_MAX_RESULTS,
            fetch_full_page=settings.fetch_full_page,
        )
    except ValueError as exc:
        notice = str(exc)
        logger.warning(notice)
        return (
            {
                "results": [],
                "backend": "tavily",
                "answer": None,
                "notices": [notice],
            },
            [notice],
            None,
            "tavily",
        )
    except Exception as exc:
        logger.exception("搜索失败: {}", exc)
        raise

    notices = list(payload.get("notices") or [])
    answer_text = payload.get("answer")
    results = payload.get("results", [])

    if notices:
        for notice in notices:
            logger.info("Search notice ({}): {}", "tavily", notice)

    logger.info(
        "Search backend={} results={} answer={}",
        "tavily",
        len(results),
        bool(answer_text),
    )

    return payload, notices, answer_text, "tavily"


def prepare_research_context(
    search_result: dict[str, Any] | None,
    answer_text: Optional[str],
) -> tuple[str, str]:
    """构建结构化上下文和来源摘要用于下游LLM节点。"""

    settings = get_settings()
    sources_summary = format_sources(search_result)
    context = deduplicate_and_format_sources(
        search_result or {"results": []},
        max_tokens_per_source=MAX_TOKENS_PER_SOURCE,
        fetch_full_page=settings.fetch_full_page,
    )

    if answer_text:
        context = f"AI直接答案：\n{answer_text}\n\n{context}"

    return sources_summary, context
