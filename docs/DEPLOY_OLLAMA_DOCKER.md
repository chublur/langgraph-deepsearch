# Ollama + Docker 本地部署 & LangSmith 可观测

## LangSmith 可观测

LangGraph / LangChain 会自动将每次 `graph.invoke`、LLM 调用上报到 [LangSmith](https://smith.langchain.com)。

### 1. 获取 API Key

1. 注册 [smith.langchain.com](https://smith.langchain.com)
2. Settings → API Keys → 创建 Key

### 2. 配置 `.env`

```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_pt_你的密钥
LANGSMITH_PROJECT=deep-research-langgraph
```

### 3. 重启服务

```powershell
uv run deep-research-serve
```

启动日志应出现：`LangSmith tracing 已启用: project=...`

### 4. 查看 Trace

在 LangSmith 控制台 → Projects → `deep-research-langgraph`，可看到：

- `plan` / `research` / `report` 各节点输入输出
- 每次 LLM 调用的 prompt 与 token
- 失败栈与耗时

### 实现位置

| 文件 | 作用 |
|------|------|
| `config.py` | 读取 `LANGSMITH_*` 环境变量 |
| `observability.py` | 启动时写入 `LANGCHAIN_TRACING_V2` 等 |
| `main.py` | lifespan 中调用 `setup_langsmith()` |

无需额外安装包（随 `langchain-core` 传递依赖）。

---

## Ollama 本地部署（不用 Docker）

### 需要改什么

只需改 **`deep_research/.env`**，代码已支持 `LLM_PROVIDER=ollama`：

```env
LLM_PROVIDER=ollama
LLM_MODEL_ID=qwen2.5:7b
LLM_API_KEY=ollama
OLLAMA_BASE_URL=http://localhost:11434
LLM_TEMPERATURE=0.1

# 搜索仍需 Tavily（或改 SEARCH_API=duckduckgo 免 Key）
TAVILY_API_KEY=tvly-xxx
```

### 本机准备

```powershell
# 安装 Ollama：https://ollama.com
ollama pull qwen2.5:7b
ollama serve   # 默认 11434
```

### 代码层变化说明

| 项目 | custom（云端） | ollama（本地） |
|------|----------------|----------------|
| `LLM_PROVIDER` | `custom` | `ollama` |
| `LLM_BASE_URL` | `https://api.deepseek.com/v1` | 自动变为 `{OLLAMA_BASE_URL}/v1` |
| `LLM_API_KEY` | 真实 Key | 填 `ollama` 占位即可 |
| `LLM_MODEL_ID` | `deepseek-chat` | `qwen2.5:7b` 等 Ollama 模型名 |

`llm.py` 的 `my_llm()` 会根据 provider 自动选择 base_url。

### 推荐模型

| 模型 | 说明 |
|------|------|
| `qwen2.5:7b` | 中文好，7B 显存友好 |
| `llama3.2:3b` | 轻量，规划质量一般 |
| `qwen2.5:14b` | 质量更好，需更多显存 |

小模型可能 json_mode 不稳定，`plan.py` 已内置 JSON 文本解析兜底。

---

## Ollama + Docker Compose 部署

### 目录文件

```
deep_research/
├── Dockerfile
├── docker-compose.yml
└── docs/DEPLOY_OLLAMA_DOCKER.md
```

`.env.example` 已包含本机 Ollama 与 Docker Ollama 两套注释配置，复制为 `.env` 后按需取消注释即可。

### 步骤

```powershell
cd deep_research
copy .env.example .env
# 编辑 .env：
#   - 注释掉「A. 云端 API」块
#   - 启用「C. Docker Compose 内 Ollama」块（OLLAMA_BASE_URL=http://ollama:11434）
#   - 填写 TAVILY_API_KEY

docker compose up -d --build

# 首次拉取模型（约数 GB，视模型而定）
docker compose exec ollama ollama pull qwen2.5:7b

# 验证
curl http://localhost:8001/healthz
curl -X POST http://localhost:8001/research -H "Content-Type: application/json" -d "{\"topic\":\"LangGraph 简介\"}"
```

### Docker 与裸机的区别

| 配置项 | 本机 Ollama | Docker Compose |
|--------|-------------|----------------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | `http://ollama:11434`（服务名） |
| API 端口 | 8001 | 8001 映射到宿主机 |
| 模型存储 | 本机 `~/.ollama` | Docker volume `ollama_data` |

### 前端对接

```env
# frontend/.env.local
VITE_API_BASE_URL=http://localhost:8001
```

### GPU（可选）

`docker-compose.yml` 中取消 `deploy.resources` 注释，并安装 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)。

### 常见问题

**Q: Docker 里 API 连不上 Ollama？**  
A: 确认 `.env` 中 `OLLAMA_BASE_URL=http://ollama:11434`，不要用 `localhost`（在 api 容器内 localhost 指向自身）。

**Q: 还需要 LLM_API_KEY 吗？**  
A: Ollama 模式填 `ollama` 占位；`main.py` 校验会跳过云端 Key 要求。

**Q: LangSmith 在 Docker 里怎么用？**  
A: 在 `.env` 设 `LANGSMITH_TRACING=true` 和 `LANGSMITH_API_KEY`，重建 api 容器即可。

**Q: 能否完全离线？**  
A: LLM 可离线（Ollama）；搜索默认 Tavily 需联网。可改 `SEARCH_API=duckduckgo` 尝试免 Key 搜索（质量可能下降）。
