"""FastAPI 入口 — 将 LangGraph 工作流暴露为 HTTP 接口。

对标 backend/src/main.py，请求/响应格式与前端保持一致。
- POST /research：同步，一次性返回报告（阶段 5）
- POST /research/stream：SSE 流式进度（阶段 6 MVP）
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from deep_research.config import LLMProvider, SearchAPI, get_settings
from deep_research.observability import setup_langsmith

logger = logging.getLogger(__name__)


class ResearchRequest(BaseModel):
    """触发一次深度研究的请求体。"""

    topic: str = Field(..., min_length=1, description="用户输入的研究主题")


class ResearchResponse(BaseModel):
    """研究完成后的 HTTP 响应。"""

    report_markdown: str = Field(..., description="Markdown 格式的结构化研究报告")
    todo_items: list[dict[str, Any]] = Field(
        default_factory=list,
        description="各任务的标题、总结、来源等结构化信息",
    )


def _validate_runtime_config() -> None:
    """调用图之前校验必要的环境变量，缺失时抛出 ValueError。"""
    settings = get_settings()
    if not settings.is_ollama() and not settings.llm_api_key:
        raise ValueError("LLM_API_KEY 未配置，请检查 deep_research/.env")
    if settings.search_api == SearchAPI.TAVILY and not settings.tavily_api_key:
        raise ValueError("TAVILY_API_KEY 未配置，请检查 deep_research/.env")


def create_app() -> FastAPI:
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        setup_langsmith(settings)
        llm_label = (
            f"ollama/{settings.llm_model_id} @ {settings.ollama_base_url}"
            if settings.is_ollama()
            else settings.llm_model_id
        )
        logger.info(
            "Deep Research (LangGraph) 已启动: llm=%s search_api=%s port=%s langsmith=%s",
            llm_label,
            settings.search_api.value,
            settings.port,
            settings.langsmith_tracing,
        )
        yield

    app = FastAPI(title="Deep Research (LangGraph)", lifespan=lifespan)

    # 允许前端跨域；localhost 与 127.0.0.1、5173/5174 需分别配置（浏览器视为不同 Origin）
    origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins or ["*"],
        # 前端 fetch 未携带 cookie，关闭 credentials 便于本地开发
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Type"],
    )

    @app.get("/healthz")
    def health_check() -> dict[str, str]:
        """存活探针，供部署/本地检查服务是否就绪。"""
        return {"status": "ok", "engine": "langgraph"}

    @app.post("/research", response_model=ResearchResponse)
    def run_research(body: ResearchRequest) -> ResearchResponse:
        """同步执行 plan → research → report 全流程，一次性返回报告。"""
        # 延迟导入，避免启动时加载 LangGraph 图（加快 healthz 响应）
        from deep_research.graph.builder import graph

        try:
            _validate_runtime_config()
            result = graph.invoke({"research_topic": body.topic.strip()})
        except ValueError as exc:
            # 配置类错误 → 400，提示用户检查 .env
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("研究失败 topic=%s", body.topic)
            raise HTTPException(status_code=500, detail="Research failed") from exc

        todo_items = result.get("todo_items") or []
        report = result.get("structured_report") or ""

        return ResearchResponse(
            report_markdown=report,
            # TypedDict 转普通 dict，便于 JSON 序列化
            todo_items=[dict(item) for item in todo_items],
        )

    @app.post("/research/stream")
    async def stream_research(body: ResearchRequest) -> StreamingResponse:
        """流式执行 plan → research → report，通过 SSE 推送进度（MVP：节点级）。"""
        from deep_research.streaming.mapper import iter_research_events

        try:
            _validate_runtime_config()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        topic = body.topic.strip()

        async def event_generator():
            async for line in iter_research_events(topic):
                yield line

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )

    return app


app = create_app()


def main() -> None:
    """uvicorn 启动入口，对应 pyproject.toml 中 deep-research-serve 脚本。"""
    settings = get_settings()
    uvicorn.run(
        "deep_research.main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
    )


if __name__ == "__main__":
    main()
