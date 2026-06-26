# deep_research API 镜像
FROM python:3.12-slim

WORKDIR /app

# 安装 uv 并同步依赖
COPY pyproject.toml uv.lock* ./
COPY src ./src
RUN pip install --no-cache-dir uv \
    && uv sync --no-dev \
    && uv pip install --system -e .

EXPOSE 8001

ENV PATH="/app/.venv/bin:$PATH"

CMD ["uvicorn", "deep_research.main:app", "--host", "0.0.0.0", "--port", "8001"]
