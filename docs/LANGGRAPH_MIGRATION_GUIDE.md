# HelloAgents Deep Research → LangGraph 迁移指南

本文档说明如何将同级目录 `backend/`（HelloAgents 版）的深度研究流水线，用 **LangGraph** 在 `deep_research/` 中重写，并给出分阶段实施步骤与优化建议。

---

## 目录

1. [背景与目标](#1-背景与目标)
2. [现有架构拆解](#2-现有架构拆解)
3. [LangGraph 图设计](#3-langgraph-图设计)
4. [分阶段实现步骤](#4-分阶段实现步骤)
5. [节点实现详解](#5-节点实现详解)
6. [流式 SSE 与前端对接](#6-流式-sse-与前端对接)
7. [工具与笔记迁移](#7-工具与笔记迁移)
8. [优化建议](#8-优化建议)
9. [测试与验收](#9-测试与验收)
10. [参考资源](#10-参考资源)

---

## 1. 背景与目标

### 1.1 为什么要用 LangGraph

| 维度 | HelloAgents 版 (`backend/`) | LangGraph 版 (`deep_research/`) |
|------|----------------------------|----------------------------------|
| 编排方式 | `DeepResearchAgent` 类 + 手动 `Thread`/`Queue` | 显式 **StateGraph**（节点 + 边） |
| 状态管理 | `SummaryState` dataclass，手动加锁 | `TypedDict` + reducer，框架合并 |
| 并行 | 多线程 + 事件队列 | `Send` API / Subgraph 原生并行 |
| 工具调用 | 文本协议 `[TOOL_CALL:note:...]` | LangChain `@tool` + 原生 tool calling |
| 可观测 | 日志 | LangSmith trace（可选） |
| 循环/反思 | 需手写 | 条件边 + 回环 |

LangGraph 的核心价值：**流程可视化、可控、可调试**，适合生产级深度研究流水线。

### 1.2 迁移原则

1. **前端尽量不改**：保持 `POST /research/stream` 与 SSE 事件类型一致。
2. **Prompt 可复用**：`backend/src/prompts.py` 的 system prompt 可直接搬进各节点。
3. **搜索逻辑可复用**：`backend/src/services/search.py` 的 Tavily 调用与上下文格式化可移植为普通 Python 函数或 `@tool`。
4. **分阶段交付**：先线性 MVP，再加并行、流式、笔记。

### 1.3 本仓库已为你准备好的内容

```
deep_research/
├── pyproject.toml          # LangGraph / LangChain 依赖
├── .env.example            # 环境变量模板
├── .python-version         # 3.12（避免 3.14 部分包编译问题）
├── run.ps1                 # 一键启动
├── src/deep_research/
│   ├── config.py           # pydantic-settings 配置
│   ├── main.py             # FastAPI 骨架（待实现 API）
│   └── graph/
│       ├── state.py        # ResearchState / TodoItem 骨架
│       ├── builder.py      # 线性图骨架（plan → research → report）
│       ├── smoke_test.py   # 验证图可编译
│       └── nodes/          # 三个节点 stub（NotImplementedError）
└── docs/LANGGRAPH_MIGRATION_GUIDE.md  # 本文档
```

---

## 2. 现有架构拆解

### 2.1 端到端流程

```mermaid
flowchart TD
    A[用户输入 research_topic] --> B[PlanningService.plan_todo_list]
    B --> C{有任务?}
    C -->|否| D[create_fallback_task]
    C -->|是| E[并行/顺序执行 _execute_task]
    D --> E
    E --> F[dispatch_search Tavily]
    F --> G[prepare_research_context]
    G --> H[SummarizationService 总结]
    H --> I[ReportingService 写报告]
    I --> J[NoteTool 持久化报告]
    J --> K[返回 SummaryStateOutput / SSE 事件]
```

### 2.2 关键源文件对照表

| 职责 | HelloAgents 文件 | LangGraph 目标位置 |
|------|-----------------|-------------------|
| 编排入口 | `backend/src/agent.py` | `graph/builder.py` |
| 状态模型 | `backend/src/models.py` | `graph/state.py` |
| 规划 | `backend/src/services/planner.py` | `graph/nodes/plan.py` |
| 搜索 | `backend/src/services/search.py` | `tools/search.py`（建议新建） |
| 总结 | `backend/src/services/summarizer.py` | `graph/nodes/research.py` |
| 报告 | `backend/src/services/reporter.py` | `graph/nodes/report.py` |
| Prompt | `backend/src/prompts.py` | `prompts.py`（建议复制） |
| 配置 | `backend/src/config.py` | `config.py`（已建） |
| HTTP | `backend/src/main.py` | `main.py`（已建骨架） |
| 工具事件 | `backend/src/services/tool_events.py` | `streaming/events.py`（可选） |

### 2.3 三个 Agent 角色

| Agent | system prompt 位置 | 输入 | 输出 |
|-------|-------------------|------|------|
| 研究规划专家 | `todo_planner_system_prompt` | 研究主题 | JSON `{tasks: [{title, intent, query}]}` |
| 任务总结专家 | `task_summarizer_instructions` | 任务 + 搜索上下文 | Markdown 任务总结 |
| 报告撰写专家 | `report_writer_instructions` | 所有任务总结 | Markdown 研究报告 |

HelloAgents 版通过 `ToolAwareSimpleAgent` + `NoteTool` 在规划/总结/报告阶段读写笔记。LangGraph 版建议用 **`@tool` + ReAct 子图** 或 **MVP 阶段先去掉笔记，只用 state 存数据**。

### 2.4 现有 SummaryState 字段

```python
# backend/src/models.py（摘要）
research_topic: str
todo_items: list[TodoItem]
web_research_results: list      # 各任务搜索上下文（累加）
sources_gathered: list            # 来源摘要（累加）
research_loop_count: int
structured_report: str | None
report_note_id / report_note_path
```

LangGraph 版已在 `graph/state.py` 定义对应 `ResearchState`，列表字段建议使用：

```python
Annotated[list[str], operator.add]
```

以便 Map-Reduce 并行时自动合并各 worker 的结果。

---

## 3. LangGraph 图设计

### 3.1 MVP：线性三节点（当前 skeleton）

适合第一步跑通，**无并行**：

```mermaid
flowchart LR
    START --> plan[plan_tasks]
    plan --> research[research_task]
    research --> report[generate_report]
    report --> END
```

对应 `graph/builder.py` 中已有代码。

**局限**：`research_task` 需在一个节点内循环处理所有 `todo_items`，逻辑会膨胀。跑通 MVP 后应升级为 Map-Reduce。

### 3.2 推荐：Map-Reduce 并行（对标现项目）

```mermaid
flowchart TD
    START --> plan
    plan --> fanout{Send 每个 task}
    fanout --> research_sub[research_task subgraph]
    research_sub --> collect[合并 task_results]
    collect --> report
    report --> persist[可选: 写笔记]
    persist --> END
```

**实现要点**（LangGraph 0.2+）：

```python
from langgraph.types import Send

def continue_to_research(state: ResearchState):
    return [
        Send("research_task", {"task": task, "research_topic": state["research_topic"]})
        for task in state["todo_items"]
    ]

workflow.add_conditional_edges("plan", continue_to_research, ["research_task"])
workflow.add_edge("research_task", "report")  # 所有 Send 完成后进入 report
```

每个 `research_task` 子节点接收 `{task, research_topic}`，返回 `{task_results: [updated_task]}`，由 reducer 合并。

### 3.3 进阶：带 Reflection 的条件边

若规划任务数 < 3 或搜索大面积失败，可回环重新规划：

```mermaid
flowchart TD
    plan --> check{任务质量 OK?}
    check -->|否, 且 retry < 2| plan
    check -->|是| research
```

```python
def route_after_plan(state: ResearchState) -> str:
    if len(state.get("todo_items", [])) < 3 and state.get("plan_retry", 0) < 2:
        return "plan"
    return "research"
```

### 3.4 Subgraph 方案（任务逻辑复杂时）

将「搜索 → 总结 → 更新笔记」封装为独立子图 `research_subgraph`，主图只负责 fan-out / fan-in。适合单任务内多步工具调用（读笔记 → 搜索 → 写笔记）。

---

## 4. 分阶段实现步骤

> 每个阶段开头都有 **「你要做什么」** 流程图，按顺序推进即可。

### 总览：9 个阶段怎么走

```mermaid
flowchart LR
    S0[阶段0<br/>环境就绪] --> S1[阶段1<br/>LLM+搜索]
    S1 --> S2[阶段2<br/>plan节点]
    S2 --> S3[阶段3<br/>research节点]
    S3 --> S4[阶段4<br/>report节点]
    S4 --> S5[阶段5<br/>同步API]
    S5 --> S6[阶段6<br/>流式SSE]
    S6 --> S7[阶段7<br/>并行Map-Reduce]
    S7 --> S8[阶段8<br/>笔记工具可选]
```

| 阶段 | 核心产出 | 是否 MVP 必需 |
|------|----------|---------------|
| 0 | 依赖装好、图能编译 | ✅ |
| 1 | `llm.py` + `tools/search.py` | ✅ |
| 2 | `plan_tasks` → `todo_items` | ✅ |
| 3 | `research_task` → 各 task 总结 | ✅ |
| 4 | `generate_report` → Markdown | ✅ |
| 5 | `POST /research` 端到端 | ✅ |
| 6 | `POST /research/stream` + 前端 | 推荐 |
| 7 | Send 并行加速 | 优化 |
| 8 | `@tool note` 持久化 | 可选 |

---

### 阶段 0：环境就绪（约 10 分钟）

**你要做什么**：搭好 Python 环境、装好依赖、确认图能编译。

```mermaid
flowchart TD
    A[进入 deep_research 目录] --> B[copy .env.example → .env]
    B --> C[填写 LLM_API_KEY / TAVILY_API_KEY 等]
    C --> D[uv sync 安装依赖]
    D --> E[uv run deep-research-smoke]
    E --> F{图编译成功?}
    F -->|是| G[✅ 环境就绪，进入阶段 1]
    F -->|否| H[检查 Python 3.12 / 依赖报错]
```

```powershell
cd deep_research
copy .env.example .env
# 编辑 .env：LLM_API_KEY、LLM_BASE_URL、LLM_MODEL_ID、TAVILY_API_KEY

uv sync
uv run deep-research-smoke    # 应输出 Nodes: ['__start__', 'plan', 'research', 'report', '__end__']
```

验收：`deep-research-smoke` 无 import 错误。

---

### 阶段 1：LLM 与搜索工具（约 1–2 小时）

**目标**：不跑图，先验证 DeepSeek + Tavily 可用。

**你要做什么**：

```mermaid
flowchart TD
    A[新建 llm.py] --> B[my_llm / get_llm 封装 ChatOpenAI]
    B --> C[新建 tools/search.py + web_search.py]
    C --> D[实现 TavilySearchTool]
    D --> E[实现 dispatch_search]
    E --> F[实现 prepare_research_context]
    F --> G[写 tests/test_search.py]
    G --> H{mock + 集成测试通过?}
    H -->|是| I[✅ 搜索链路可用]
    H -->|否| J[检查 .env / API Key / 网络]
```

1. 新建 `src/deep_research/llm.py`：

```python
from langchain_openai import ChatOpenAI
from deep_research.config import get_settings

def get_llm() -> ChatOpenAI:
    s = get_settings()
    return ChatOpenAI(
        model=s.llm_model_id,
        api_key=s.llm_api_key,
        base_url=s.llm_base_url,
        temperature=s.llm_temperature,
    )
```

2. 新建 `src/deep_research/tools/search.py`，从 `backend/src/services/search.py` 移植：
   - `dispatch_search(query, config, loop_count)`
   - `prepare_research_context(search_result, answer_text, config)`
   - 可去掉对 `hello_agents.SearchTool` 的依赖，直接调用 `TavilyClient`

3. 写 `tests/test_search.py` 或用脚本手动调用一次搜索。

验收：给定 query，能返回结构化 results。

---

### 阶段 2：实现 plan 节点（约 2–3 小时）

**目标**：输入 `research_topic`，输出 `todo_items`。

**你要做什么**：

```mermaid
flowchart TD
    A[复制 prompts.py] --> B[定义 TaskPlan / TaskPlanList]
    B --> C[实现 nodes/plan.py]
    C --> D[LLM + with_structured_output]
    D --> E[解析 tasks → todo_items]
    E --> F{tasks 为空?}
    F -->|是| G[create_fallback_task 兜底]
    F -->|否| H[返回 3~5 个任务]
    G --> I[return todo_items]
    H --> I
    I --> J[单独测试 plan 节点]
    J --> K[✅ plan 验收通过]
```

1. 复制 `backend/src/prompts.py` → `deep_research/src/deep_research/prompts.py`
2. 定义 Pydantic 模型（**替代 JSON 字符串解析**）：

```python
from pydantic import BaseModel, Field

class TaskPlan(BaseModel):
    title: str = Field(max_length=20)
    intent: str
    query: str

class TaskPlanList(BaseModel):
    tasks: list[TaskPlan]
```

3. 在 `plan.py` 中：

```python
from deep_research.llm import get_llm
from deep_research.prompts import todo_planner_system_prompt, todo_planner_instructions, get_current_date

def plan_tasks(state: ResearchState) -> dict:
    llm = get_llm().with_structured_output(TaskPlanList)
    prompt = todo_planner_instructions.format(
        current_date=get_current_date(),
        research_topic=state["research_topic"],
    )
    result: TaskPlanList = llm.invoke([
        ("system", todo_planner_system_prompt.strip()),
        ("human", prompt),
    ])
    todo_items = [
        {"id": i, "title": t.title, "intent": t.intent, "query": t.query, "status": "pending"}
        for i, t in enumerate(result.tasks, start=1)
    ]
    if not todo_items:
        # 对标 create_fallback_task
        todo_items = [{
            "id": 1, "title": "基础背景梳理",
            "intent": "收集主题的核心背景与最新动态",
            "query": f"{state['research_topic']} 最新进展",
            "status": "pending",
        }]
    return {"todo_items": todo_items}
```

4. 临时修改 `builder.py`：在 `plan` 后加 `END`，用 `graph.invoke({"research_topic": "AI Agent 2026 技能要求"})` 测试。

验收：`todo_items` 含 3–5 条或 1 条 fallback。

---

### 阶段 3：实现 research 节点（约 3–4 小时）

**目标**：对每个 task 搜索 + LLM 总结，写回 `summary`。

**你要做什么**：

```mermaid
flowchart TD
    A[读取 todo_items] --> B{遍历每个 task}
    B --> C[dispatch_search 搜索]
    C --> D{有 results?}
    D -->|否| E[status=skipped]
    D -->|是| F[prepare_research_context]
    F --> G[summarize_one_task LLM总结]
    G --> H[status=completed 写入 summary]
    E --> I[加入 completed 列表]
    H --> I
    I --> J{还有下一个 task?}
    J -->|是| B
    J -->|否| K[return state 更新]
    K --> L[写 tests/test_research.py 验证]
    L --> M[✅ research 验收通过]
```

**MVP（单节点内 for 循环所有 task）**：

```python
def research_task(state: ResearchState) -> dict:
    updates = {"web_research_results": [], "sources_gathered": [], "research_loop_count": 0}
    completed: list[TodoItem] = []

    for task in state["todo_items"]:
        payload, notices, answer, backend = dispatch_search(
            task["query"], settings, state.get("research_loop_count", 0)
        )
        if not payload or not payload.get("results"):
            task["status"] = "skipped"
            completed.append(task)
            continue

        sources_summary, context = prepare_research_context(payload, answer, settings)
        summary = summarize_one_task(state, task, context)  # 调用 LLM

        task["status"] = "completed"
        task["summary"] = summary
        task["sources_summary"] = sources_summary
        completed.append(task)

        updates["web_research_results"].append(context)
        updates["sources_gathered"].append(sources_summary)
        updates["research_loop_count"] += 1

    return {**updates, "todo_items": completed}
```

`summarize_one_task` 逻辑参考 `backend/src/services/summarizer.py` 的 `_build_prompt` + `agent.run`。

验收：每个 task 有 `summary` 和 `sources_summary`。

---

### 阶段 4：实现 report 节点（约 1–2 小时）

**目标**：汇总所有 task 总结，生成 Markdown 研究报告。

**你要做什么**：

```mermaid
flowchart TD
    A[读取 todo_items 含 summary] --> B[拼接各任务 title/intent/summary/sources]
    B --> C[system: report_writer_instructions]
    C --> D[LLM invoke 生成报告]
    D --> E[strip_tool_calls 后处理]
    E --> F[return structured_report]
    F --> G{报告含五节结构?}
    G -->|是| H[✅ report 验收通过]
    G -->|否| I[调整 prompt / 输入格式]
```

参考 `backend/src/services/reporter.py`：

1. 将所有 task 的 title / intent / summary / sources 拼成 user message
2. system prompt 使用 `report_writer_instructions`
3. 调用 `get_llm().invoke(...)`，返回 `{"structured_report": markdown}`

验收：输出含「背景概览 / 核心洞见 / 证据与数据 / 风险与挑战 / 参考来源」五节。

---

### 阶段 5：串起完整图 + 同步 API（约 2 小时）

**目标**：plan → research → report 一条链路跑通，提供 HTTP 接口。

**你要做什么**：

```mermaid
flowchart TD
    A[完善 graph/builder.py 三节点连线] --> B[plan → research → report → END]
    B --> C[main.py 实现 POST /research]
    C --> D[graph.invoke research_topic]
    D --> E[返回 report_markdown + todo_items]
    E --> F[curl 或 Postman 测试]
    F --> G{返回完整报告?}
    G -->|是| H[✅ 同步 API 验收通过]
    G -->|否| I[逐节点 debug / LangSmith trace]
```

在 `main.py` 实现：

```python
@app.post("/research")
def run_research(body: ResearchRequest):
    result = graph.invoke({"research_topic": body.topic})
    return {
        "report_markdown": result.get("structured_report", ""),
        "todo_items": result.get("todo_items", []),
    }
```

验收：`curl -X POST http://localhost:8001/research -H "Content-Type: application/json" -d "{\"topic\":\"量子计算进展\"}"` 返回报告。

---

### 阶段 6：流式 SSE（约 4–6 小时）

**目标**：前端能实时看到规划、搜索、总结、报告进度。

**你要做什么**：

```mermaid
flowchart TD
    A[main.py 实现 POST /research/stream] --> B[graph.astream_events 监听]
    B --> C[新建 streaming/mapper.py]
    C --> D[LangGraph 事件 → SSE 格式]
    D --> E1[type: status]
    D --> E2[type: todo_list]
    D --> E3[type: task_status / sources]
    D --> E4[type: task_summary_chunk]
    D --> E5[type: final_report / done]
    E1 --> F[前端 VITE_API_BASE_URL=8001]
    E2 --> F
    E3 --> F
    E4 --> F
    E5 --> F
    F --> G{Vue UI 逐步更新?}
    G -->|是| H[✅ 流式验收通过]
    G -->|否| I[对照 App.vue 事件类型排查]
```

对标 `backend/src/agent.py` 的 `run_stream`，前端 `frontend/src/services/api.ts` 消费以下事件：

| 事件 type | 触发时机 | 主要字段 |
|-----------|----------|----------|
| `status` | 流程开始/提示 | `message`, `step?`, `task_id?` |
| `todo_list` | 规划完成 | `tasks`, `step` |
| `task_status` | 任务状态变更 | `task_id`, `status`, `title`, `summary?` |
| `sources` | 搜索完成 | `task_id`, `latest_sources`, `raw_context`, `backend` |
| `task_summary_chunk` | 总结流式片段 | `task_id`, `content` |
| `tool_call` | 工具调用 | `tool`, `parameters`, `result` |
| `final_report` | 报告完成 | `report`, `note_id?`, `note_path?` |
| `done` | 结束 | — |
| `error` | 异常 | `detail` |

**LangGraph 映射方式**：

```python
async def event_iterator(topic: str):
    yield sse({"type": "status", "message": "初始化研究流程"})
    async for event in graph.astream_events(
        {"research_topic": topic},
        version="v2",
    ):
        # 根据 event["event"] / event["name"] 转换成上表格式
        ...
    yield sse({"type": "done"})
```

常用 event 类型：

- `on_chain_start` / `on_chain_end` — 节点级进度
- `on_chat_model_stream` — LLM token 流 → `task_summary_chunk`
- `on_tool_start` / `on_tool_end` — → `tool_call`

建议新建 `streaming/mapper.py` 专门做转换，避免 `main.py` 膨胀。

验收：现有 Vue 前端切 `VITE_API_BASE_URL=http://localhost:8001` 后 UI 正常展示进度。

---

### 阶段 7：并行 Map-Reduce（约 3–4 小时）

**目标**：多任务并行搜索+总结，缩短总耗时。

**你要做什么**：

```mermaid
flowchart TD
    A[plan 产出 todo_items] --> B[conditional_edges + Send API]
    B --> C1[research_task 任务1]
    B --> C2[research_task 任务2]
    B --> C3[research_task 任务N]
    C1 --> D[reducer 合并 task_results]
    C2 --> D
    C3 --> D
    D --> E[report 节点]
    E --> F{3 任务总耗时 ≈ 最慢单任务?}
    F -->|是| G[✅ 并行验收通过]
    F -->|否| H[检查 Send / reducer 配置]
```

将阶段 3 的 for 循环改为 `Send` fan-out（见 §3.2），缩短多任务总耗时。

验收：3 个 task 总耗时接近最慢单个 task，而非三者之和。

---

### 阶段 8：笔记工具（可选，约 4 小时）

**目标**：任务/报告持久化到 notes 目录，支持多 Agent 协作读写。

**你要做什么**：

```mermaid
flowchart TD
    A[新建 tools/notes.py] --> B[@tool note create/read/update]
    B --> C{接入方式}
    C -->|简单| D[report 后直接写 md 文件]
    C -->|完整| E[plan/research/report 绑定 ReAct Agent]
    E --> F[读笔记 → 执行 → 写回笔记]
    D --> G[notes/report_时间戳.md]
    F --> H[notes_index.json 可选]
    G --> I[✅ 笔记验收]
    H --> I
```

HelloAgents 版用 `NoteTool` + 文本 `[TOOL_CALL:note:...]`。LangGraph 版推荐：

```python
from langchain_core.tools import tool
from pathlib import Path
import json

@tool
def note(action: str, title: str = "", content: str = "", note_id: str = "", note_type: str = "task_state") -> str:
    """Create/read/update research notes in the notes workspace."""
    ...
```

在 `plan` / `research` / `report` 节点使用 `create_react_agent` 或在节点内显式 `llm.bind_tools([note])`。

**MVP 可跳过**：报告直接写 `notes/report_{timestamp}.md` 即可。

---

## 5. 节点实现详解

### 5.1 plan_tasks

| 项目 | 说明 |
|------|------|
| 输入 state 字段 | `research_topic` |
| 输出 state 字段 | `todo_items` |
| LLM | `with_structured_output(TaskPlanList)` |
| 对标代码 | `backend/src/services/planner.py` |
| 注意 | 去掉对 `[TOOL_CALL:note:...]` 的依赖，MVP 不写笔记 |

### 5.2 research_task

| 项目 | 说明 |
|------|------|
| 输入 | `todo_items` 中单个 task（Map-Reduce）或全部（MVP） |
| 输出 | 更新后的 task、`web_research_results`、`sources_gathered` |
| 外部调用 | Tavily API |
| 对标代码 | `backend/src/agent.py` `_execute_task` |
| 边界 | 无搜索结果 → `status: skipped`，不调用总结 LLM |

### 5.3 generate_report

| 项目 | 说明 |
|------|------|
| 输入 | 全部 `todo_items`（含 summary） |
| 输出 | `structured_report` |
| 对标代码 | `backend/src/services/reporter.py` |
| 后处理 | `strip_tool_calls`、去除 thinking tokens（可从 backend utils 移植） |

---

## 6. 流式 SSE 与前端对接

### 6.1 前端期望

- 接口：`POST /research/stream`
- Content-Type 响应：`text/event-stream`
- 格式：`data: {JSON}\n\n`
- 终止：`type === "done"` 或 `type === "error"`

### 6.2 端口与 CORS

| 服务 | 端口 | 说明 |
|------|------|------|
| HelloAgents backend | 8000 | 现网 |
| LangGraph deep_research | **8001** | 避免冲突 |

前端开发时：

```env
# frontend/.env.development
VITE_API_BASE_URL=http://localhost:8001
```

### 6.3 并行任务的 step / stream_token

HelloAgents 版为每个 task 分配 `stream_token: task_{id}` 和 `step` 序号。LangGraph 并行时在 `Send` payload 里带上 `task_id`，mapper 写入 SSE 事件即可。

---

## 7. 工具与笔记迁移

### 7.1 搜索

**不要**继续依赖 `hello_agents.SearchTool`（会引入 huggingface_hub 等额外依赖）。

直接使用：

```python
from tavily import TavilyClient

client = TavilyClient(api_key=settings.tavily_api_key)
response = client.search(query=query, max_results=5, include_answer=True)
```

格式化逻辑复制 `backend/src/utils.py` 中的 `format_sources`、`deduplicate_and_format_sources`。

### 7.2 笔记

| 方案 | 复杂度 | 说明 |
|------|--------|------|
| A. 无笔记 | 低 | state 足够，最后写一份 md |
| B. 简单文件读写 | 中 | `@tool` 读写 `notes/*.md` |
| C. 复刻 NoteTool 索引 | 高 | 兼容现有 `notes_index.json` |

建议：**阶段 1–6 用方案 A，阶段 8 按需升级至 B**。

---

## 8. 优化建议

### 8.1 相比 HelloAgents 版的改进点

1. **Structured Output 替代 JSON 解析**  
   规划节点用 Pydantic schema，避免 `planner.py` 里正则提取 JSON 失败。

2. **去掉文本 Tool Call 协议**  
   `[TOOL_CALL:note:...]` 易泄漏到用户可见输出；LangChain 原生 tool calling 更可靠。

3. **用 LangGraph Send 替代 Thread + Queue**  
   并行逻辑更清晰，无需手动 `_state_lock`。

4. **LangSmith 追踪（已实现）**  
   在 `.env` 设置 `LANGSMITH_TRACING=true` + `LANGSMITH_API_KEY`，启动时 `observability.py` 自动注入环境变量。详见 [`docs/DEPLOY_OLLAMA_DOCKER.md`](DEPLOY_OLLAMA_DOCKER.md)。

5. **Checkpoint 支持断点续跑**  
   ```python
   from langgraph.checkpoint.memory import MemorySaver
   graph = workflow.compile(checkpointer=MemorySaver())
   ```
   长时间研究任务中断后可从上次节点继续。

6. **搜索 query 二次优化**  
   在 plan 与 search 之间加 `optimize_query` 节点（教材 6.5 节「理解 → 搜索」模式），提升 Tavily 命中率。

7. **Human-in-the-loop（可选）**  
   规划完成后 `interrupt_before=["research"]`，前端展示 todo_list 让用户确认/编辑后再继续。

8. **结果去重与引用统一**  
   在 report 前加 `dedupe_sources` 节点，合并多 task 重复 URL，报告参考文献更干净。

9. **失败重试策略**  
   搜索节点失败时：Tavily → DuckDuckGo 回退（条件边），对标现项目 `notices` 机制。

10. **温度分离**  
    规划/报告 `temperature=0`，总结可用 `0.3` 增加分析深度（可配置）。

### 8.2 性能建议

- 并行 task 数上限：建议 `min(len(todo_items), 5)`，避免 Tavily 速率限制。
- LLM 调用：总结阶段可用 streaming，报告阶段一次性生成。
- 缓存：相同 `query` 24h 内可缓存 Tavily 结果（可选 Redis / 文件缓存）。

### 8.3 代码组织建议

```
src/deep_research/
├── config.py
├── llm.py
├── prompts.py          # 从 backend 复制
├── main.py
├── tools/
│   ├── search.py
│   └── notes.py        # 可选
├── graph/
│   ├── state.py
│   ├── builder.py
│   └── nodes/
│       ├── plan.py
│       ├── research.py
│       └── report.py
└── streaming/
    ├── mapper.py       # astream_events → SSE
    └── schemas.py      # SSE event TypedDict
```

---

## 9. 测试与验收

### 9.1 单元测试

| 测试 | 内容 |
|------|------|
| `test_plan.py` | mock LLM，验证 todo_items 结构 |
| `test_search.py` | mock Tavily 或集成测试（需 API key） |
| `test_graph.py` | 端到端 invoke，断言 report 非空 |

### 9.2 集成验收清单

- [ ] `uv run deep-research-smoke` 通过
- [ ] `plan` 对固定主题返回 ≥1 个 task
- [ ] 单 task 搜索 + 总结成功
- [ ] 完整 `graph.invoke` 输出 Markdown 报告
- [ ] `/research/stream` 前端 UI 逐步更新
- [ ] 与 backend 同主题对比，报告质量相当或更好
- [ ] 无 API key 时有明确 error 事件，不 silent fail

### 9.3 推荐测试主题

```
探索 AI Agent 岗位在 2026 所需的技术栈和入职需求
量子计算 2025 商业化进展
RAG 与 Agent 结合的最佳实践
```

---

## 10. 参考资源

### 10.1 本仓库

| 路径 | 内容 |
|------|------|
| `backend/src/agent.py` | 现网编排逻辑 |
| `backend/src/prompts.py` | 全部 system prompt |
| `backend/src/services/*.py` | 各阶段服务实现 |
| `frontend/src/App.vue` | SSE 事件消费（约 699–932 行） |
| `docs/chapter6/第六章 框架开发实践.md` §6.5 | LangGraph 教程 + Tavily 示例 |

### 10.2 外部文档

- [LangGraph 概念](https://langchain-ai.github.io/langgraph/concepts/)
- [Map-Reduce / Send API](https://langchain-ai.github.io/langgraph/how-tos/map-reduce/)
- [Streaming](https://langchain-ai.github.io/langgraph/how-tos/streaming/)
- [Structured Output](https://python.langchain.com/docs/how_to/structured_output/)
- [Tavily Python SDK](https://docs.tavily.com/)

---

## 附录 A：最小可运行 invoke 示例

完成阶段 2–4 后，可在项目根目录执行：

```python
# scripts/run_once.py（可自行创建）
from deep_research.graph.builder import graph

if __name__ == "__main__":
    out = graph.invoke({"research_topic": "LangGraph 工作流最佳实践"})
    print(out.get("structured_report", "（尚未实现 report 节点）"))
```

```powershell
uv run python scripts/run_once.py
```

---

## 附录 B：常见问题

**Q: 为什么用 Python 3.12 而不是 3.14？**  
A: 部分依赖（如 brotli）在 3.14 上可能缺少预编译 wheel，需本地 C++ 编译工具。`.python-version` 已固定 3.12。

**Q: 能否与 backend 共用同一份 .env？**  
A: 可以复制 `backend/.env` 到 `deep_research/.env`，注意端口改为 8001。

**Q: 必须先实现笔记吗？**  
A: 不必。HelloAgents 版笔记主要用于多 Agent 协作；LangGraph 版用 state 传递即可，笔记是增强项。

**Q: SERPAPI_API_KEY 需要吗？**  
A: 不需要。仅使用 Tavily 时配置 `TAVILY_API_KEY` 即可。

---

## 附录 C：LangSmith 与 Ollama / Docker 部署

完整步骤见 **[`docs/DEPLOY_OLLAMA_DOCKER.md`](DEPLOY_OLLAMA_DOCKER.md)**，摘要如下。

### LangSmith

```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_pt_xxx
LANGSMITH_PROJECT=deep-research-langgraph
```

代码：`observability.py` → `main.py` lifespan 调用 `setup_langsmith()`。

### Ollama 本机

```env
LLM_PROVIDER=ollama
LLM_MODEL_ID=qwen2.5:7b
LLM_API_KEY=ollama
OLLAMA_BASE_URL=http://localhost:11434
```

`llm.py` 自动将 base_url 设为 `{OLLAMA_BASE_URL}/v1`，无需改节点代码。

### Ollama + Docker Compose

```powershell
copy .env.example .env
# 启用「C. Docker Compose 内 Ollama」配置块
docker compose up -d --build
docker compose exec ollama ollama pull qwen2.5:7b
```

Compose 内 API 访问 Ollama 用 **`http://ollama:11434`**（服务名，不是 localhost）。

---

*文档版本：0.2.0 | 含 LangSmith + Ollama/Docker 部署说明*
