# Deep Research API（LangGraph 版）

> 基于 **LangGraph** 的深度研究 Agent 后端：输入主题 → 自动规划任务 → 联网检索 → 生成结构化 Markdown 报告。  
> 配套前端仓库：[deep-research-web](https://github.com/chublur/deep-research-web)（Vue3 前端）

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.4%2B-green)](https://langchain-ai.github.io/langgraph/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688)](https://fastapi.tiangolo.com/)

---

## 效果演示

配套前端 [deep-research-web](https://github.com/chublur/deep-research-web) 联调后的界面示意（主题：*探索人工智能在 2026 年的重点突破*）：

### 1. 输入研究主题

![输入研究主题](docs/screenshots/01-input.png)

### 2. 研究进行中：任务清单与 SSE 实时进度

![研究进行中](docs/screenshots/02-researching.png)

### 3. 研究完成：来源链接与任务总结

![研究完成](docs/screenshots/03-completed.png)

---

## 项目亮点

| 维度 | 说明 |
|------|------|
| **Agent 编排** | LangGraph 三节点流水线：`plan` → `research` → `report` |
| **流式体验** | SSE 推送任务清单、来源、总结、最终报告，前端实时展示 |
| **LLM 可切换** | 支持云端 API（DeepSeek/OpenAI）与本地 Ollama，改 `.env` 即可 |
| **可观测** | 可选接入 LangSmith，追踪每个节点的 LLM 调用 |
| **容器化** | Docker Compose 一键启动 API + Ollama |

### 架构图

```
用户主题
   │
   ▼
┌─────────┐    ┌───────────┐    ┌─────────┐
│  plan   │───▶│  research │───▶│ report  │
│ 任务规划 │    │ 搜索+总结  │    │ 报告合成 │
└─────────┘    └───────────┘    └─────────┘
                    │
              Tavily / DuckDuckGo
                    │
              LLM（云端 / Ollama）
```

### 核心目录

```
src/deep_research/
├── graph/
│   ├── builder.py          # LangGraph 图组装
│   ├── state.py            # 状态定义
│   └── nodes/              # plan / research / report 节点
├── streaming/
│   ├── mapper.py           # 图执行 → SSE 事件映射
│   └── schemas.py          # 与前端对齐的事件类型
├── tools/search.py         # 联网搜索
├── main.py                 # FastAPI 入口
└── config.py               # 环境变量配置
```

---

## 快速开始

### 方式一：本地开发

```powershell
cd deep_research
copy .env.example .env          # 填写 LLM_API_KEY、TAVILY_API_KEY
uv sync
uv run deep-research-smoke      # 验证 LangGraph 图可编译
.\run.ps1                       # 启动 API，默认 http://0.0.0.0:8001
```

验证：

```powershell
curl http://localhost:8001/healthz
```

### 方式二：Docker Compose（Ollama + API）

```powershell
copy .env.example .env
# 编辑 .env：注释「A. 云端 API」，启用「C. Docker Compose 内 Ollama」
docker compose up -d --build
docker compose exec ollama ollama pull qwen2.5:7b
curl http://localhost:8001/healthz
```

详细说明见 [`docs/DEPLOY_OLLAMA_DOCKER.md`](docs/DEPLOY_OLLAMA_DOCKER.md)。

---

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/healthz` | 健康检查 |
| `POST` | `/research` | 同步研究，一次性返回报告 |
| `POST` | `/research/stream` | SSE 流式研究（前端使用） |

**请求体示例：**

```json
{
  "topic": "LangGraph 在 2026 年的应用趋势"
}
```

**SSE 事件类型：** `status` · `todo_list` · `task_status` · `sources` · `task_summary_chunk` · `tool_call` · `final_report` · `error`

---

## 环境变量

复制 `.env.example` 为 `.env`，按需配置：

| 变量 | 说明 |
|------|------|
| `LLM_PROVIDER` | `custom`（云端）或 `ollama`（本地） |
| `LLM_API_KEY` | 云端 API Key；Ollama 模式填 `ollama` |
| `TAVILY_API_KEY` | 搜索 API Key |
| `CORS_ORIGINS` | 允许的前端 Origin，逗号分隔 |
| `LANGSMITH_TRACING` | 可选，开启 LangSmith 追踪 |

---

## 与前端联调

1. 启动本仓库 API（端口 **8001**）
2. 克隆前端仓库 [deep-research-web](https://github.com/chublur/deep-research-web)
3. 在前端 `.env.local` 中设置：

```env
VITE_API_BASE_URL=http://localhost:8001
```

4. 前端 `npm run dev`，访问 http://localhost:5174

---

## 面试演示建议（3 分钟版）

> 适合「展示 GitHub + 口头讲解」，不必现场 live demo。

1. **— 背景**  
   「这是一个深度研究 Agent：用户输入主题，系统自动拆解子任务、联网搜索、汇总成报告。」

2. **— 架构**  
   打开 `graph/builder.py`：「用 LangGraph 定义 plan → research → report 线性流水线；research 节点内循环执行搜索与总结。」

3. **— 亮点**  
   - `streaming/mapper.py`：图执行结果映射为 SSE 事件，与前端 TypedDict 对齐  
   - `config.py`：LLM 提供商可切换，支持 Ollama 本地部署  
   - `docker-compose.yml`：API + Ollama 一键起

4. **— 成果**  
   展示 [`docs/screenshots/`](docs/screenshots/) 中的截图：输入主题 → 任务清单 → 来源链接 → 最终 Markdown 报告。

**建议准备的文件路径（面试时直接打开）：**

- `src/deep_research/graph/builder.py` — 图结构
- `src/deep_research/graph/nodes/plan.py` — 任务规划与 JSON 解析兜底
- `src/deep_research/streaming/mapper.py` — SSE 流式
- `src/deep_research/main.py` — FastAPI 入口

---

## 技术栈

- **编排：** LangGraph + LangChain
- **Web：** FastAPI + Uvicorn
- **搜索：** Tavily（可切换 DuckDuckGo）
- **LLM：** OpenAI 兼容 API / Ollama
- **包管理：** uv

---

