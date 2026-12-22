# ai-agent-search — 基于 LangGraph 的企业级工具调用 Agent 学习项目

> 面向企业采购订单和供应订单场景的 Agent 学习项目。
>
> 项目模拟一个企业订单智能助手：大模型理解用户目标、选择业务工具、观察工具结果，并继续决策或生成回答。项目包含工具调用循环、Agentic RAG、会话记忆、导出确认、MCP 外部工具和 Elasticsearch 混合检索。

## 1. 项目定位

这是一个尽量精简、但覆盖 Agent 开发核心面试点的项目：

| 能力 | 实现方式 |
|---|---|
| Agent 推理循环 | LangGraph `StateGraph` 中的 `agent ⇄ tools` 循环 |
| 确定性快速路径 | 纯编码查询直接查询 ES，不调用大模型 |
| LLM 工具调用 | 模型通过 Function Calling 选择工具并生成参数 |
| Agentic RAG | 工具检索订单，模型基于工具返回的文档生成最终回答 |
| 混合检索 | Elasticsearch 关键词 BM25 + KNN 向量召回，使用 RRF 融合 |
| 本地精排 | jieba 分词 + rank-bm25 对候选订单再次排序 |
| 会话记忆 | LangGraph Checkpointer，按 `user_id + session_id` 保存消息 |
| Human-in-the-Loop | 导出前调用 `interrupt()`，询问用户是否导出及导出目录 |
| MCP 接入 | 本地模拟 ERP MCP Server，动态发现并转换成 LangChain 工具 |
| API 服务 | FastAPI 提供搜索、导出确认恢复和健康检查接口 |
| 测试 | 使用脚本化模型和真实 MCP 子进程验证核心行为 |

纯编码查询走确定性快速路径，复杂的自然语言和条件查询进入统一的工具调用 Agent。

## 2. Agent 工作流

核心图定义在 [graph.py](src/ai_agent_search/agents/graph.py)：

```mermaid
flowchart TD
    START --> AUTH["auth：鉴权"]
    AUTH -->|"auth_passed=false"| END_NODE["END"]
    AUTH -->|"纯编码"| FAST["fast_path：直接查询 ES"]
    AUTH -->|"复杂查询"| AGENT["agent：LLM 决策"]
    FAST --> END_NODE
    AGENT -->|"有 tool_calls"| TOOLS["tools：ToolNode 执行工具"]
    TOOLS -->|"ToolMessage 观察结果"| AGENT
    AGENT -->|"无 tool_calls：最终回答"| END_NODE
```

一次请求会经历：

1. 用户请求进入 `auth` 节点。
2. 鉴权失败直接结束。
3. 纯 6~20 位编码进入 `fast_path`，直接查询 Elasticsearch 并结束，不调用大模型。
4. 其他复杂查询进入 `agent`，Agent 把历史消息和工具列表发给大模型。
5. 如果模型返回 `tool_calls`，`ToolNode` 执行对应工具，结果以 `ToolMessage` 返回 Agent。
6. 模型不再请求工具时，输出最终回答并结束。

响应中的 `execution_mode` 会标明本轮执行方式：`fast_path` 表示确定性编码查询，`agent` 表示进入了大模型工具循环。纯订单 ID（如 `po-001`）仍会进入 Agent，由 `get_order_detail` 工具处理。

这就是典型的 ReAct 风格 Agent 循环：

```text
理解目标 → 选择工具 → 执行工具 → 观察结果 → 更新判断 → 回答或继续调用工具
```

Agent 共享状态定义在 [state.py](src/ai_agent_search/agents/state.py)：

| 字段 | 作用 |
|---|---|
| `query` | 本轮用户查询 |
| `user_id` / `session_id` | 会话身份和持久化线程标识 |
| `auth_passed` | 鉴权结果，失败时立即结束 |
| `iterations` | 本轮 Agent 已执行的推理步数 |
| `execution_mode` | 本轮使用 `fast_path` 还是 `agent` |
| `direct_documents` | 快速路径直接查询到的结构化文档 |
| `messages` | 消息历史，使用 `add_messages` 追加并持久化 |

为了避免 Agent 无限循环：

- `settings.agent.max_iterations` 默认限制最多 4 轮推理。
- `settings.agent.max_history_messages` 默认只向模型提供最近 20 条消息。
- 工具异常由 `ToolNode(handle_tool_errors=True)` 转成可观察的工具错误。
- 模型调用失败时返回兜底回复，不让整个服务崩溃。

## 3. 业务工具

工具定义在 `src/ai_agent_search/tools/`，启动时会和 MCP 工具一起绑定给大模型。

| 工具 | 类型 | 作用 |
|---|---|---|
| `search_orders` | 内置 | 关键词 + 向量混合检索订单，可按订单类型和企业过滤 |
| `lookup_order_by_encoding` | 内置 | 按 6~20 位订单编码精确查询 |
| `get_order_detail` | 内置 | 根据 `po-001` 等订单 ID 查询详情 |
| `export_orders` | 内置导出工具 | 查询后询问用户是否导出及导出目录，确认后写出 CSV 文件 |
| `erp_get_supplier_status` | MCP | 查询供应商合作状态和交付周期 |
| `erp_get_approval_status` | MCP | 查询订单审批状态 |

项目严格保持只读：不提供修改、取消或创建业务订单的工具，只提供查询和导出。

`search_orders` 的检索流程：

```text
查询文本
  ├── ES multi_match 关键词召回
  └── ES KNN 向量召回
          │
          ▼
     RRF 融合与去重
          │
          ▼
 可选按企业过滤 → 本地 BM25 精排 → JSON 文档结果
```

工具返回稳定的 JSON 结构：

```json
{
  "documents": [
    {
      "doc_id": "po-001",
      "name": "采购订单202608241349",
      "encoding": "126325483658",
      "object_type": "purchase_order"
    }
  ],
  "returned": 1,
  "matched_total": 1
}
```

这样 Agent 能理解工具结果，程序也能从 `ToolMessage` 中提取本次命中的结构化 `documents` 返回给 API 调用方。

## 4. Agentic RAG

传统 RAG 常见结构是“检索节点 → 独立回答节点”。本项目把两段合并进 Agent 循环：

1. 模型决定调用 `search_orders` 或其他查询工具。
2. 工具从 Elasticsearch 检索订单并返回文档。
3. 文档作为 `ToolMessage` 进入消息历史。
4. 下一轮 Agent 根据这些真实文档生成最终回答。

因此，最终回答就是 RAG 的生成阶段，检索证据和回答在同一条 Agent 轨迹里完成。这样做有几个好处：

- 省掉一次重复的大模型调用。
- 模型可以根据第一次结果决定是否继续调用工具，例如再查详情或审批状态。
- 最终回答中的订单信息来自工具证据。
- API 同时返回 `answer`、`documents` 和 `tool_calls`，便于审计和调试。

如果产品只需要订单列表，不需要自然语言回答，可以直接使用 `search_orders` 的结果，不必使用完整 Agent。

## 5. 会话记忆

项目使用 LangGraph `InMemorySaver` 作为 Checkpointer：

```python
checkpointer = InMemorySaver()
graph = workflow.compile(checkpointer=checkpointer)
```

每一轮请求都会生成：

```python
{"configurable": {"thread_id": f"{user_id}:{session_id}"}}
```

同一个 `user_id + session_id` 下，`messages` 会由 Checkpointer 保存并追加。例如：

1. 用户问：“查询A企业的采购订单。”
2. 用户继续问：“只看钢铁基体的。”
3. 大模型能看到上一轮消息和工具结果，理解“只看钢铁基体的”是在上一轮条件下继续筛选。

当前使用的内存 Checkpointer 适合学习和单进程演示，服务重启后会话会丢失。生产环境应替换为：

- `PostgresSaver`：数据库持久化。
- `Redis` 或 `MongoDB`：分布式会话状态。
- 定期清理历史消息，避免上下文无限增长。
- 权限每次重新校验，不能直接复用历史中的权限信息。

## 6. Human-in-the-Loop：导出确认

本项目是只读项目，不提供修改、取消或创建订单的工具。Human-in-the-Loop 用在导出前确认：Agent 暂停并询问用户是否需要导出查询结果，以及希望把文件写到哪个目录。

如果用户只发起普通查询，Agent 可以在最终回答末尾询问是否需要导出，但不会自行调用导出工具。用户明确要求导出后，`export_orders` 工具会在写出文件之前调用 `interrupt()`：

```python
confirmation = interrupt({
    "tool_name": "export_orders",
    "arguments": {
        "query": query,
        "destination": destination,
    },
    "message": "是否导出本次查询结果？可指定导出根目录下的子目录。",
})
```

完整流程：

```text
用户：把A企业的采购订单导出为 CSV
  ↓
Agent 调用 export_orders
  ↓
interrupt 暂停并询问：是否导出？导出到哪个目录？
  ↓
POST /search 返回 status=waiting_user 和 human_prompt
  ↓
用户调用 POST /search/resume，提交 confirmed=true 和 destination=reports/2026
  ↓
Agent 恢复、查询订单并生成 CSV 文件
  ↓
业务订单数据保持不变
```

等待用户确认时，`POST /search` 返回类似：

```json
{
  "query": "导出A企业的采购订单",
  "session_id": "s-export",
  "status": "waiting_user",
  "answer": "",
  "documents": [],
  "human_prompt": {
    "tool_name": "export_orders",
    "arguments": {
      "query": "A企业的采购订单",
      "enterprise": "A企业",
      "destination": ""
    },
    "message": "是否导出本次查询结果？可指定导出根目录下的子目录，例如 reports/2026；拒绝则不会生成文件。"
  }
}
```

用户确认并指定目录：

```bash
curl -X POST http://localhost:8000/search/resume -H "Content-Type: application/json" -d '{"user_id":"demo-user","session_id":"s-export","confirmed":true,"destination":"reports/2026","comment":"导出到报表目录"}'
```

恢复时必须使用相同的 `user_id` 和 `session_id`，因为 LangGraph 依靠 `thread_id` 找回暂停的 Checkpoint。

导出安全规则：

- 导出格式固定为 CSV。
- 默认导出根目录由 `EXPORT_ROOT` 配置，默认值为项目下的 `exports/`。
- 用户只能指定导出根目录内的子目录，系统会阻止 `../` 等目录穿越。
- 用户选择不导出时，不创建任何文件。
- 导出操作不会修改 Elasticsearch 中的业务订单数据。

真实生产系统中还可以增加导出任务审计、文件过期清理、敏感字段脱敏和下载权限控制。

## 7. MCP 接入

项目包含一个本地模拟 ERP MCP Server：[erp_server.py](src/ai_agent_search/mcp/erp_server.py)。

它使用 `FastMCP` 暴露两个工具：

- `get_supplier_status(supplier)`：查询供应商履约状态。
- `get_approval_status(order_id)`：查询订单审批状态。

[main.py](src/ai_agent_search/main.py) 启动时，通过 [mcp_tools.py](src/ai_agent_search/mcp/mcp_tools.py) 连接 MCP Server：

```text
应用启动
  ↓
启动本地 ERP MCP Server（stdio）
  ↓
MCPToolManager 初始化会话并 list_tools
  ↓
把 MCP JSON Schema 转成 Pydantic 参数模型
  ↓
转换成 LangChain StructuredTool
  ↓
和内置工具一起绑定给 Agent
```

对应工具名为：

- `erp_get_supplier_status`
- `erp_get_approval_status`

如果 MCP Server 启动失败，应用会记录日志并降级为只使用内置订单工具，不影响基础查询。生产环境中 MCP 更适合连接 ERP、OA、CRM、供应商系统等外部能力，不宜把所有内部函数都强行包装成 MCP。

## 8. 大模型使用位置

重构后，项目中只有一处大模型调用节点：

| 位置 | 作用 |
|---|---|
| `agent` 节点 | 理解目标、选择工具、生成工具参数、观察工具结果并生成最终 RAG 回答 |

纯编码查询在 `fast_path` 中直接执行，不经过大模型。其余查询（包括 `po-001` 这类订单 ID 查询）进入 `agent` 节点。项目中不再存在独立的 NL2DSL 节点或单独的 RAG 总结节点。

以下部分不使用生成式大模型：

- Elasticsearch 关键词检索：内置 BM25。
- 向量召回：本地 sentence-transformers 嵌入模型。
- 本地重排：jieba + rank-bm25。
- 鉴权、会话持久化、MCP 协议通信。

模型通过 `langchain_openai.ChatOpenAI` 接入 OpenAI 兼容接口，配置项在 [config.py](src/ai_agent_search/config.py)：

- `LLM_MODEL`：默认 `qwen-max`
- `OPENAI_API_KEY`：模型 API Key
- `OPENAI_BASE_URL`：OpenAI 兼容接口地址

## 9. 项目结构

```text
ai_agent_search/
├── pyproject.toml
├── .env / .env.example
├── data/sample_data.json
├── src/ai_agent_search/
│   ├── __main__.py                     # CLI 入口
│   ├── main.py                         # FastAPI、MCP 生命周期、搜索与审批接口
│   ├── config.py                       # ES / LLM / Embedding / Search / Agent 配置
│   ├── core/models.py                  # 请求、响应、订单、工具轨迹和审批模型
│   ├── agents/
│   │   ├── state.py                    # AgentState 消息状态
│   │   └── graph.py                    # Agent 图、循环、记忆、HITL 和响应构建
│   ├── tools/
│   │   ├── order_tools.py              # 混合搜索、编码查询、订单详情
│   │   └── export_tools.py             # 导出确认与 CSV 文件生成
│   ├── mcp/
│   │   ├── mcp_tools.py                # MCP 客户端和 LangChain 工具适配
│   │   └── erp_server.py               # 本地模拟 ERP MCP Server
│   ├── retrieval/
│   │   ├── es_client.py                # AsyncElasticsearch 单例
│   │   ├── keyword_recall.py           # 关键词召回
│   │   ├── vector_recall.py            # KNN 向量召回
│   │   └── recall_merger.py            # RRF 融合
│   ├── embeddings/embedding_service.py # sentence-transformers 封装
│   ├── ranking/bm25_reranker.py        # 本地 BM25 精排
│   └── data/index_data.py              # 示例数据向量化与索引
└── tests/
    ├── test_agent.py                   # 循环、记忆、步数限制、HITL
    └── test_tools.py                   # 业务工具和 MCP 测试
```

## 10. 技术栈与术语速查

| 名词 | 通俗解释 | 在本项目中的用途 |
|---|---|---|
| LangGraph | 编排有状态 Agent 的图运行框架 | 构建 `auth → agent ⇄ tools` 图 |
| Tool Calling | 模型输出“调用哪个工具和参数” | Agent 自主选择订单查询和外部能力 |
| ToolNode | LangGraph 提供的工具执行节点 | 执行模型生成的 `tool_calls` |
| Checkpointer | 保存图状态的持久化组件 | 保存消息历史、支持多轮对话和导出确认恢复 |
| interrupt / Command | 暂停与恢复图执行 | 导出前等待用户确认和目录输入 |
| Human-in-the-Loop | 人在关键步骤中参与决策 | 导出前确认是否导出以及目标目录 |
| MCP | 连接 AI 应用与外部系统的开放协议 | 把模拟 ERP 工具提供给 Agent |
| RAG | 检索增强生成 | 工具先找订单，模型基于证据回答 |
| Elasticsearch | 支持全文和向量检索的搜索数据库 | 存储订单文档及 Embedding |
| RRF | Reciprocal Rank Fusion，倒数排名融合 | 融合关键词和向量两路召回结果 |
| BM25 | 文本相关性打分算法 | 关键词召回和本地精排 |
| jieba | 中文分词工具 | 为 BM25 切分中文订单文本 |
| sentence-transformers | 文本向量化模型库 | 将订单和查询转换成向量 |
| FastAPI | Python Web 接口框架 | 提供搜索、审批恢复和健康检查接口 |
| uvicorn | 运行 FastAPI 的 Web 服务器 | 监听 HTTP 端口并处理并发请求 |
| Pydantic | 数据校验和序列化工具 | 校验请求、响应和工具参数 |

## 11. 快速开始

### 11.1 环境要求

- Python 3.11 或更高版本
- Elasticsearch 8.x
- 可访问的大模型 OpenAI 兼容接口

示例索引使用 Elasticsearch 默认文本分词器，不再强制要求安装 IK Analyzer 插件。

### 11.2 安装依赖

```bash
cd ai_agent_search

python3 -m venv .venv
source .venv/bin/activate

pip install -e .
```

需要运行测试和代码检查时：

```bash
pip install -e ".[dev]"
```

### 11.3 配置环境变量

```bash
cp .env.example .env
```

```dotenv
OPENAI_API_KEY=your-api-key-here
OPENAI_BASE_URL=https://your-openai-compatible-endpoint/v1
LLM_MODEL=qwen-max

ES_USERNAME=elastic
ES_PASSWORD=changeme

EXPORT_ROOT=exports
```

### 11.4 启动 Elasticsearch

```bash
docker run -d --name es -p 9200:9200 -p 9300:9300 -e "discovery.type=single-node" -e "xpack.security.enabled=false" -e "ES_JAVA_OPTS=-Xms1g -Xmx1g" docker.elastic.co/elasticsearch/elasticsearch:8.14.3
```

检查连接：

```bash
curl -s http://localhost:9200/_cat/indices?v
```

### 11.5 索引示例数据

```bash
python3 -m ai_agent_search.data.index_data
```

脚本会读取 `data/sample_data.json`，生成向量并写入 `ai_agent_search_all` 索引。

### 11.6 启动 API

```bash
uvicorn ai_agent_search.main:app --host 0.0.0.0 --port 8000 --reload
```

健康检查：

```bash
curl http://localhost:8000/health
```

## 12. 使用示例

### 12.1 订单查询

```bash
curl -X POST http://localhost:8000/search -H "Content-Type: application/json" -d '{"query":"查询A企业的钢铁基体采购订单","user_id":"u-001","session_id":"s-001"}'
```

编码精确查询：

```bash
curl -X POST http://localhost:8000/search -H "Content-Type: application/json" -d '{"query":"126325485758","user_id":"u-001","session_id":"s-002"}'
```

该请求会返回 `execution_mode="fast_path"`，直接查询 Elasticsearch，不调用大模型。

### 12.2 多轮会话记忆

使用相同的 `user_id` 和 `session_id` 连续调用：

```text
第 1 轮：查询A企业的订单
第 2 轮：只看采购订单
第 3 轮：把第一条订单的审批状态告诉我
```

Checkpointer 会保留前面的消息，模型可以结合上下文继续调用工具。

### 12.3 查询 ERP 审批状态

```bash
curl -X POST http://localhost:8000/search -H "Content-Type: application/json" -d '{"query":"查询 po-002 的审批状态","user_id":"u-001","session_id":"s-001"}'
```

Agent 会选择 MCP 工具 `erp_get_approval_status`。

### 12.4 人工确认导出

本项目只提供查询和导出。以下示例会把 A企业的采购订单导出到 `reports/2026`。

第一步：请求导出。

```bash
curl -X POST http://localhost:8000/search -H "Content-Type: application/json" -d '{"query":"把A企业的采购订单导出到 reports/2026","user_id":"u-001","session_id":"s-export"}'
```

接口不会立即写文件，而是返回 `status=waiting_user` 和 `human_prompt`。

第二步：确认导出目录。

```bash
curl -X POST http://localhost:8000/search/resume -H "Content-Type: application/json" -d '{"user_id":"u-001","session_id":"s-export","confirmed":true,"destination":"reports/2026","comment":"确认导出"}'
```

第三步：Agent 恢复执行，在 `EXPORT_ROOT/reports/2026` 下生成 CSV 文件，并返回导出路径和订单数量。业务订单数据保持不变。

### 12.5 命令行使用

```bash
python3 -m ai_agent_search "查询A企业的采购订单"
python3 -m ai_agent_search "查询 po-002 的审批状态"
python3 -m ai_agent_search "导出A企业的采购订单到 reports/2026"
```

执行导出时，CLI 会询问是否导出以及导出目录。

## 13. 测试与检查

```bash
PYTHONPATH=src python3 -m pytest -q
python3 -m ruff check src tests
```

测试覆盖：

- 鉴权失败时 Agent 不执行。
- 纯编码查询走确定性快速路径，不调用大模型；纯订单 ID 查询仍进入 Agent。
- Agent 调用工具后生成回答并返回文档证据。
- 相同会话可以读取历史消息，不同会话相互隔离。
- Agent 达到最大推理步数后自动停止。
- 导出工具会暂停询问用户，确认后在允许的导出目录生成文件。
- 导出目录不能越出 `EXPORT_ROOT` 指定范围。
- 业务工具的结果过滤和序列化。
- 真实启动 MCP Server、发现工具并调用 ERP 工具。

## 14. 设计取舍与生产化方向

当前项目为了学习 Agent 核心机制，做了这些取舍：

- 当前确定性快速路径只覆盖纯编码查询，其余查询进入 LLM Agent。
- 鉴权节点当前恒返回通过。生产环境应接入 JWT、SSO 或权限中心，并在 FastAPI 依赖或网关层返回 401/403，不能直接信任请求体里的 `user_id`。
- 会话记忆使用 `InMemorySaver`。生产环境应使用 PostgreSQL、Redis 或 MongoDB Checkpointer。
- 项目严格只读，不提供修改业务订单的工具；导出文件只允许写入 EXPORT_ROOT 指定目录。生产环境如要扩展写操作，应单独设计权限、审批、幂等和审计。
- MCP 当前连接本地 stdio Server。生产环境可接入企业 ERP、OA、CRM 的远程 MCP 服务，并增加身份认证和按用户授权。
- 尚未接入完整的 Trace、评测集和告警。生产环境应记录模型调用、工具参数、工具结果、Token、延迟和错误，并建立离线回归测试。

面试时可以这样概括项目：

> 这是一个基于 LangGraph 的企业订单工具调用 Agent。它通过 ReAct 风格的工具循环自主决定查询方式，使用 Elasticsearch 混合检索和 MCP 工具获取证据，基于工具结果完成 RAG 回答；使用 Checkpointer 实现多轮记忆，通过 interrupt 和 Command 在导出前询问用户是否导出及目标目录，并对工具循环设置了最大步数和异常降级。
