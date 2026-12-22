# ai-agent-search — 基于 LangGraph 的企业级 AI 智能搜索 Agent 平台

> 面向企业采购订单与供应订单场景的智能搜索系统。用户输入订单编码或自然语言后，系统会完成意图识别、路由分发、文档召回、可选重排，并基于检索结果生成回答。
>
> 整条链路由 LangGraph 编排，通过共享状态在节点之间传递上下文，并由 Elasticsearch 同时提供关键词倒排与向量检索能力。

## 1. 快速理解

可以把项目理解成一条“智能搜索流水线”：

- 前台接收用户问题，例如“查询A企业的采购订单”。
- 调度节点判断问题类型，决定走编码查询、垂直搜索、自然语言搜索还是关键词兜底。
- 搜索节点到 Elasticsearch 中找到候选订单。
- 必要时用本地 BM25 对候选订单重新排序，留下最相关的少量结果。
- RAG 节点把检索结果交给大模型，整理成一段容易阅读的回答。

这里的 **Agent** 是承担明确职责的程序节点。各节点不直接互相调用，而是从共享的 `SearchState` 读取信息、写回结果，由 LangGraph 根据状态决定下一步执行哪个节点。

项目包含两条工作线：

1. **离线入库**：`data/index_data.py` 读取订单数据，用 sentence-transformers 生成向量，再把订单文本和向量写入 Elasticsearch。
2. **在线查询**：FastAPI 或 CLI 接收查询，执行 LangGraph 工作流，最后返回结构化订单列表和自然语言回答。

## 2. 核心能力

| 能力 | 说明 |
|---|---|
| 编码精确查询 | 6~20 位纯数字当作订单编码，使用 ES `term` 精确匹配，最多返回 1 条 |
| 垂直条件搜索 | 识别「采购订单」「供应订单」等业务对象，定向查询并过滤 `object_type` |
| 自然语言搜索 | 尝试用 LLM 把自然语言转成 ES DSL，再执行检索；DSL 不可用时退回 `multi_match` |
| 关键词兜底 | 关键词 BM25 与向量语义召回并行执行，合并去重后再做本地 BM25 精排 |
| RAG 回答 | 基于最终检索文档生成简洁回答；无文档时直接返回固定提示，不调用大模型 |
| 意图缓存 | 当前只在垂直搜索分支记录缓存键，作为后续接入 Redis 的预留接口 |
| MCP 工具层 | 预留外部工具注册与调用能力，例如 ERP、数据库，目前尚未接入主流程 |
| HTTP 接口 | FastAPI 提供 `POST /search` 和 `GET /health` |

## 3. 技术栈与术语速查

主要技术选型：

- 工作流编排：LangGraph
- 大模型接入：LangChain + langchain-openai，连接 OpenAI 兼容接口
- 向量嵌入：sentence-transformers，默认模型 `shibing624/text2vec-base-chinese`
- 搜索存储：Elasticsearch 8.x，支持倒排索引与 KNN 向量检索
- 中文分词与重排：jieba + rank-bm25
- Web 服务：FastAPI + uvicorn
- 数据校验：Pydantic 2
- 外部工具协议：MCP（Model Context Protocol）

| 名词 | 通俗解释 | 在项目中的用途 |
|---|---|---|
| Agent | 承担某项职责的程序模块 | 负责鉴权、意图识别、搜索或回答生成中的一个环节 |
| LangGraph / DAG | 把多个步骤连成有向无环图的编排框架 | 控制节点顺序、条件分支，并在节点间传递状态 |
| Elasticsearch | 支持全文检索和向量检索的搜索数据库 | 存储订单，完成关键词召回和向量召回 |
| ES DSL | 描述 Elasticsearch 查询条件的 JSON 结构 | LLM 将自然语言转换成 DSL 后交给 ES 执行 |
| NL2DSL | Natural Language to DSL，自然语言转查询语句 | 把“查询A企业的采购订单”转成可执行的 ES 查询 |
| jieba | 中文分词工具 | 在本地重排前把订单文本和查询拆成词语 |
| BM25 | 经典文本相关性打分算法 | 根据词频、词的稀有程度和文档长度给候选文档打分 |
| rank-bm25 | Python 的 BM25 实现库 | 在候选小集合上重新计算 BM25 分数 |
| sentence-transformers | 把句子转换为数值向量的工具库 | 生成订单向量和查询向量，用于语义召回 |
| Embedding / 向量 | 用一组数字表示文本语义 | 语义相近的文本，其向量距离通常更近 |
| KNN / 余弦相似度 | 在高维向量空间中寻找最接近的向量 | 找出与查询语义最接近的订单 |
| RAG | Retrieval-Augmented Generation，检索增强生成 | 先找文档，再让大模型依据文档生成回答 |
| FastAPI | Python Web 接口框架 | 定义 HTTP 接口、请求模型和响应模型 |
| uvicorn | 运行 FastAPI 应用的 Web 服务器 | 监听端口并接收 HTTP 请求 |
| Pydantic | Python 数据校验与序列化工具 | 校验请求、响应和订单对象 |
| MCP | 接入外部工具和服务的统一协议 | 预留 ERP、数据库等外部工具扩展能力 |

## 4. 项目结构

```text
ai_agent_search/
├── pyproject.toml                         # 项目依赖、构建配置与 Ruff 规则
├── .env / .env.example                    # LLM、Elasticsearch 等环境变量
├── data/
│   └── sample_data.json                   # 示例订单数据
├── src/ai_agent_search/
│   ├── __main__.py                        # CLI 入口
│   ├── main.py                            # FastAPI 入口与生命周期管理
│   ├── config.py                          # ES、LLM、Embedding、Search 配置
│   ├── core/models.py                     # 枚举、订单、意图、请求与响应模型
│   ├── agents/
│   │   ├── state.py                       # SearchState 共享工作流状态
│   │   ├── graph.py                       # 构建并编译 LangGraph 工作流
│   │   ├── coordinator.py                 # 条件路由与 RAG 节点
│   │   └── sub_agents/
│   │       ├── auth_agent.py              # 鉴权占位节点
│   │       ├── intent_recognition_agent.py
│   │       ├── encoding_search_agent.py
│   │       ├── vertical_search_agent.py
│   │       ├── natural_language_agent.py
│   │       └── keyword_fallback_agent.py
│   ├── retrieval/
│   │   ├── es_client.py                   # Elasticsearch 异步客户端
│   │   ├── keyword_recall.py              # 关键词召回
│   │   ├── vector_recall.py               # 向量召回
│   │   ├── recall_merger.py               # 并行召回与合并去重
│   │   └── nl2dsl.py                      # 大模型自然语言转 DSL
│   ├── embeddings/embedding_service.py    # sentence-transformers 封装
│   ├── ranking/bm25_reranker.py           # jieba + BM25 本地精排
│   ├── rag/rag_generator.py               # 大模型 RAG 回答生成
│   ├── cache/intent_cache.py              # 内存意图缓存
│   ├── data/index_data.py                 # 示例数据向量化与入库
│   └── mcp/mcp_tools.py                   # MCP 外部工具管理
└── tests/test_intent_recognition.py       # 意图识别测试
```

## 5. 工作流与 Agent 协作

### 5.1 工作流 DAG（当前实现）

工作流定义在 [graph.py](src/ai_agent_search/agents/graph.py)，核心结构如下：

```mermaid
flowchart TD
    START --> AUTH["auth：鉴权占位"]
    AUTH --> INTENT["intent_recognition：意图识别"]
    INTENT -->|"auth_passed=false"| END_NODE["END"]
    INTENT -->|"ENCODING"| ENCODING["encoding_search：编码精确搜索"]
    INTENT -->|"VERTICAL_SEARCH"| VERTICAL["vertical_search：垂直条件搜索"]
    INTENT -->|"NATURAL_LANGUAGE"| NL["natural_language_search：自然语言搜索"]
    INTENT -->|"KEYWORD_FALLBACK"| FALLBACK["keyword_fallback：关键词兜底"]
    ENCODING --> RAG["rag_answer：RAG 回答生成"]
    VERTICAL --> RAG
    NL --> RAG
    FALLBACK --> RAG
    RAG --> END_NODE
```

所有搜索分支共享固定入口和出口：`START → auth → intent_recognition → 四选一搜索 → rag_answer → END`。当前 `auth` 是恒通过的占位实现，鉴权结果仍由意图识别后的条件路由函数检查。

#### 鉴权短路设计建议

接入真实鉴权后，推荐把鉴权失败判断前移到 `auth` 节点之后，让失败请求直接进入 `END`，避免继续执行意图识别、缓存读写或后续模型调用：

```python
def route_after_auth(state: SearchState) -> str:
    if state.get("auth_passed", False):
        return "intent_recognition"
    return "end"
```

对应的图边应改成：

```python
workflow.add_edge(START, "auth")
workflow.add_conditional_edges(
    "auth",
    route_after_auth,
    {
        "intent_recognition": "intent_recognition",
        "end": END,
    },
)
```

这样 `route_after_auth` 负责鉴权短路，`dispatch_by_query_type` 负责按查询类型分发，职责更清晰。当前代码尚未应用这项调整，因此上方 DAG 仍展示现有实现。

LangGraph 的价值主要有三点：

- **状态统一**：所有节点共享 `SearchState`，不需要逐层传递参数。
- **流程清晰**：固定步骤使用普通边，类型判断使用条件边。
- **易于扩展**：增加一种查询类型时，可以新增节点并在路由表注册。

### 5.2 SearchState：节点共享的“任务单”

[state.py](src/ai_agent_search/agents/state.py) 中的 `SearchState` 是整条链路的共享上下文。每个节点读取自己需要的字段，并返回一个只包含更新内容的字典，LangGraph 会将其合并进状态。

| 阶段 | 主要字段 | 说明 |
|---|---|---|
| 请求输入 | `query`、`user_id`、`session_id`、`page`、`page_size`、`filters` | 来自 HTTP 请求或 CLI |
| 意图识别 | `query_type`、`intents`、`search_objects`、`object_types` | 决定后续搜索分支和业务对象 |
| 检索结果 | `candidate_documents`、`final_documents`、`total`、`encoding_match` | 粗排候选、最终结果与命中数量 |
| 鉴权与错误 | `auth_passed`、`error` | 当前鉴权恒为通过 |
| 回答 | `answer`、`cache_hit` | 最终自然语言回答与缓存命中标记 |

### 5.3 意图识别与路由

意图识别位于 [intent_recognition_agent.py](src/ai_agent_search/agents/sub_agents/intent_recognition_agent.py)，使用正则表达式和业务关键词，不调用大模型。路由优先级从高到低为：

| 优先级 | QueryType | 触发条件 | 搜索节点 |
|---|---|---|---|
| 1 | `ENCODING` | 输入为 6~20 位纯数字 | 编码精确搜索 |
| 2 | `VERTICAL_SEARCH` | 命中「采购/采购订单」或「供应/供应订单」，且不含自然语言触发词 | 垂直条件搜索 |
| 3 | `NATURAL_LANGUAGE` | 含「查询、搜索、查找、显示、列出、找、是什么、有哪些、多少、哪个/哪些/哪里」等表达 | 自然语言搜索 |
| 4 | `KEYWORD_FALLBACK` | 以上条件均不满足 | 关键词兜底 |

典型路由示例：

| 输入 | 路由结果 | 原因 |
|---|---|---|
| `126325485758` | 编码精确搜索 | 6~20 位纯数字 |
| `采购订单` | 采购订单垂直搜索 | 命中业务关键词，且没有自然语言触发词 |
| `查询A企业的采购订单` | 自然语言搜索 | 命中“查询”，同时保留“采购”对象类型过滤 |
| `1440 基体` | 关键词兜底 | 未命中编码、垂直关键词或自然语言触发词 |

路由函数 `dispatch_by_query_type` 位于 [coordinator.py](src/ai_agent_search/agents/coordinator.py)。当前实现中它先检查 `auth_passed`，再根据 `query_type` 选择对应的搜索节点；推荐的鉴权短路调整见 5.1 节。

### 5.4 节点协作关系

| 节点 | 读取 | 写入 | 下一节点 |
|---|---|---|---|
| `auth` | 请求上下文 | `auth_passed=True` | 意图识别 |
| `intent_recognition` | `query`、用户和会话信息 | `query_type`、`intents`、对象类型 | 条件路由 |
| `encoding_search` | 识别出的编码 | 最多 1 条精确匹配订单 | RAG |
| `vertical_search` | 对象类型、关键词、分页信息 | 对应子索引中的订单 | RAG |
| `natural_language_search` | 原始查询、对象类型 | 候选文档、最终文档、总数 | RAG |
| `keyword_fallback` | 原始查询、对象类型 | 混合召回结果与重排结果 | RAG |
| `rag_answer` | 查询、最终文档 | 自然语言回答 | END |

### 5.5 多路召回与重排

关键词兜底使用“粗排 → 精排”两阶段检索：

```text
用户查询
  ├── 关键词召回：ES multi_match，取前 50 条
  └── 向量召回：ES KNN，取前 50 条
                 │
                 ▼
       合并去重，按 doc_id 保留最高分
                 │
                 ▼
      candidate_documents（最多 50 条）
                 │
                 ▼ 候选超过 10 条时
      jieba 分词 + BM25Okapi 本地重排
                 │
                 ▼
       final_documents（最多 10 条）→ RAG 回答
```

- Elasticsearch 负责从大量数据中快速筛出候选文档。
- 本地 BM25 对较小的候选集合重新计算相关性，减少无关结果。
- 大模型只阅读最终保留的少量文档，避免无效 token 消耗。

## 6. 大模型使用位置

当前代码中只有两处会调用生成式大模型，二者都使用 `langchain_openai.ChatOpenAI` 连接 OpenAI 兼容接口：

| 用途 | 调用位置 | 触发条件 | 输入与输出 |
|---|---|---|---|
| 自然语言转 ES 查询 | [nl2dsl.py](src/ai_agent_search/retrieval/nl2dsl.py) 的 `nl_to_dsl()` | 请求进入自然语言搜索分支 | 输入用户原话，输出 Elasticsearch Query DSL 的 JSON |
| 根据检索结果生成回答 | [rag_generator.py](src/ai_agent_search/rag/rag_generator.py) 的 `generate_rag_answer()` | 任意搜索分支得到非空 `final_documents` 后 | 输入用户查询和最终订单列表，输出自然语言回答 |

模型名称、API Key 和接口地址在 [config.py](src/ai_agent_search/config.py) 中配置，默认模型名为 `qwen-max`，可通过 `LLM_MODEL`、`OPENAI_API_KEY`、`OPENAI_BASE_URL` 覆盖。

以下环节不调用生成式大模型：

- 意图识别：正则表达式和关键词规则。
- 关键词召回：Elasticsearch 内置 BM25。
- 向量召回：本地 sentence-transformers 向量模型，只负责文本表示。
- 本地精排：jieba + rank-bm25。
- 鉴权、缓存和 MCP 管理模块。

NL2DSL 的降级行为需要注意：模型返回内容不是合法 JSON 时，代码会退回本地关键词 DSL；当前代码没有捕获 `llm.ainvoke()` 本身的网络或接口异常。

## 7. 核心模块详解

### 7.1 数据模型

[models.py](src/ai_agent_search/core/models.py) 定义项目中的枚举和 Pydantic 数据模型。

| 类型 | 作用 | 关键取值或字段 |
|---|---|---|
| `QueryType` | 查询路由类型 | `encoding`、`vertical_search`、`natural_language`、`keyword_fallback` |
| `SearchObjectType` | 业务对象类型 | `purchase_order`、`supply_order`、`unknown` |
| `IntentType` | 意图类型 | `query_by_encoding`、`query_by_condition`、`query_by_natural_language`、`multi_intent` |
| `SearchDocument` | 搜索命中的订单 | `doc_id`、`name`、`encoding`、`description`、`object_type`、`score`、`source` |
| `SearchIntent` | 意图与槽位 | `intent_type`、`search_object`、`slots`、`raw_query` |
| `SearchRequest` | HTTP 请求 | `query`、`user_id`、`session_id`、`page`、`page_size`、`filters` |
| `SearchResponse` | HTTP 响应 | `query_type`、`intents`、`documents`、`total`、`answer`、`cache_hit` |

### 7.2 检索层

- [es_client.py](src/ai_agent_search/retrieval/es_client.py)：懒加载 `AsyncElasticsearch` 单例，CLI 和 FastAPI 退出时关闭连接。
- [keyword_recall.py](src/ai_agent_search/retrieval/keyword_recall.py)：使用 `multi_match` 检索名称、描述和编码，权重为 `name^3`、`description^2`、`encoding`，支持按对象类型过滤。
- [vector_recall.py](src/ai_agent_search/retrieval/vector_recall.py)：将查询编码为 768 维向量，通过 ES KNN 检索 `embedding` 字段，默认取 50 条，候选池 `num_candidates=500`。
- [recall_merger.py](src/ai_agent_search/retrieval/recall_merger.py)：并行执行关键词和向量召回，按 `doc_id` 去重，重复文档取最高分，并用 `+` 记录多路命中来源。
- `retrieval/__init__.py`：提供 `parse_es_hits()`，统一将 ES 命中结果转换为 `SearchDocument`。

### 7.3 向量嵌入与本地重排

[embedding_service.py](src/ai_agent_search/embeddings/embedding_service.py) 使用单例懒加载 sentence-transformers 模型：

- 默认模型：`shibing624/text2vec-base-chinese`
- 默认设备：CPU
- 默认对向量做归一化，便于使用余弦相似度

索引文档时将名称、描述、企业和材料拼接后编码：

```python
text = f"{doc['name']} {doc['description']} {doc.get('enterprise', '')} {doc.get('material', '')}"
```

[bm25_reranker.py](src/ai_agent_search/ranking/bm25_reranker.py) 使用 `jieba.cut_for_search()` 分词，再通过 `BM25Okapi` 对候选文本重新打分，默认保留前 10 条。中文没有天然空格，jieba 的作用就是把文本拆成 BM25 能够比较的词。

### 7.4 RAG 节点：作用和边界

RAG 是 Retrieval-Augmented Generation，即“检索增强生成”。项目里的 `rag_answer` 节点只负责生成阶段，具体实现在 [coordinator.py](src/ai_agent_search/agents/coordinator.py) 和 [rag_generator.py](src/ai_agent_search/rag/rag_generator.py)。

执行步骤：

1. 读取用户查询和 `final_documents`。
2. 将每条订单的名称、编码、类型和描述格式化为编号文本块。
3. 将用户查询和文档上下文一起发给大模型。
4. System Prompt 要求模型只依据检索文档回答，突出名称、编码和描述。
5. 将模型返回的内容写入 `answer`。

没有检索到文档时，节点直接返回固定提示，不调用大模型。

RAG 节点不会改变召回和排序结果。`final_documents` 在进入该节点前已经确定，RAG 只是额外生成一个 `answer` 字段。因此，如果产品只需要订单列表或表格，精排后可以直接返回 `documents`；如果需要对话式搜索助手，RAG 可以把多条订单汇总成更易读的回答。

使用 RAG 的代价是增加一次大模型调用，带来额外延迟和费用，也存在模型误解上下文的可能。当前项目对任意非空搜索结果都会调用 RAG，包括编码精确查询；后续可以增加开关，或者对明确编码查询直接返回结构化结果。

### 7.5 缓存、MCP 与配置

**缓存**：[intent_cache.py](src/ai_agent_search/cache/intent_cache.py) 使用内存字典，键为 `MD5(query-user_id-session_id)`，值为对象类型列表。当前只有垂直搜索分支写入缓存，识别流程本身并未跳过，主要作为后续接入 Redis 的预留接口。

**MCP**：[mcp_tools.py](src/ai_agent_search/mcp/mcp_tools.py) 提供 `MCPToolManager`，支持注册 stdio 模式的外部 MCP Server、发现工具和调用工具。该模块目前尚未挂入 LangGraph 工作流。

```python
manager = get_mcp_tool_manager()
await manager.register_server("erp", "node", ["./erp-mcp-server.js"])
await manager.call_tool("erp.query_order", {"order_no": "126325485758"})
```

**配置**：[config.py](src/ai_agent_search/config.py) 聚合所有运行参数：

| 配置类 | 关键字段 | 默认值或环境变量 |
|---|---|---|
| `ElasticsearchConfig` | `hosts`、`username`、`password`、`index_prefix` | `http://localhost:9200`、`elastic`、`changeme`、`ai_agent_search` |
| `EmbeddingConfig` | `model_name`、`device`、`normalize_embeddings` | `shibing624/text2vec-base-chinese`、CPU、开启 |
| `LLMConfig` | `model`、`api_key`、`base_url`、`temperature`、`max_tokens` | `LLM_MODEL`、`OPENAI_API_KEY`、`OPENAI_BASE_URL` |
| `CacheConfig` | `backend`、`redis_host`、`redis_port`、`ttl_seconds` | 内存、`localhost:6379`、300 秒；Redis 尚未实现 |
| `SearchConfig` | `top_k_recall`、`top_k_rerank`、`enable_parallel_recall` | 50、10、开启 |

## 8. 快速开始

### 8.1 环境要求

- Python 3.11 或更高版本
- Elasticsearch 8.x，客户端版本限制为 `&lt;9.0.0`
- IK Analyzer：`index_data.py` 的索引 mapping 使用了 `ik_max_word`，使用默认导入脚本前需要安装 IK 插件，或者把 mapping 改为 Elasticsearch 内置的 `standard` 分词器

### 8.2 安装依赖

```bash
cd ai_agent_search

python3 -m venv .venv
source .venv/bin/activate

pip install -e .
```

需要运行测试或代码检查时安装开发依赖：

```bash
pip install -e ".[dev]"
```

### 8.3 配置环境变量

```bash
cp .env.example .env
```

在 `.env` 中配置：

```dotenv
OPENAI_API_KEY=sk-xxxxxxxxxxxx
OPENAI_BASE_URL=https://your-endpoint/v1
LLM_MODEL=qwen-max
ES_USERNAME=elastic
ES_PASSWORD=changeme
```

### 8.4 启动 Elasticsearch

使用 Docker 启动单节点 Elasticsearch：

```bash
docker run -d --name es -p 9200:9200 -p 9300:9300 -e "discovery.type=single-node" -e "xpack.security.enabled=false" -e "ES_JAVA_OPTS=-Xms1g -Xmx1g" docker.elastic.co/elasticsearch/elasticsearch:8.14.3
```

连通性检查：

```bash
curl -s http://localhost:9200/_cat/indices?v
```

### 8.5 索引示例数据

```bash
python3 -m ai_agent_search.data.index_data
```

脚本会读取 `data/sample_data.json`，使用 sentence-transformers 生成向量，创建 `ai_agent_search_all` 索引，并写入订单和向量。

> 注意：垂直搜索节点会查询 `ai_agent_search_purchase_order` 或 `ai_agent_search_supply_order`。默认脚本只创建 `ai_agent_search_all`，所以直接体验“采购订单”垂直分支前，需要另外建立对应子索引，或者调整垂直搜索的索引选择逻辑。

### 8.6 命令行测试

```bash
# 编码精确查询
python3 -m ai_agent_search "126325485758"

# 垂直条件查询
python3 -m ai_agent_search "采购订单"

# 自然语言查询，会调用 LLM 生成 DSL
python3 -m ai_agent_search "查询A企业的采购订单"

# 关键词兜底
python3 -m ai_agent_search "1440 基体"
```

### 8.7 启动 HTTP 服务

```bash
uvicorn ai_agent_search.main:app --host 0.0.0.0 --port 8000 --reload
```

健康检查：

```bash
curl http://localhost:8000/health
```

搜索请求：

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query":"查询A企业的采购订单","user_id":"u-001","session_id":"s-001","page":1,"page_size":10,"filters":{}}'
```

## 9. 数据格式说明

`data/sample_data.json` 中的订单结构如下：

```json
[
  {
    "doc_id": "po-001",
    "name": "采购订单202608241349",
    "encoding": "126325483658",
    "description": "A企业的钢铁基体采购的订单记录",
    "object_type": "purchase_order",
    "enterprise": "A企业",
    "material": "钢铁基体"
  }
]
```

| 字段 | 说明 |
|---|---|
| `doc_id` | 文档主键，也是 Elasticsearch 的 `_id`，重复导入会覆盖 |
| `name` | 订单名称，关键词搜索权重最高 |
| `encoding` | 业务编码，用于精确查询和关键词搜索 |
| `description` | 订单描述 |
| `object_type` | `purchase_order` 或 `supply_order` |
| `enterprise` | 企业名称 |
| `material` | 材料类型 |

入库时还会自动生成：

- `embedding`：768 维 `dense_vector`，使用 cosine 相似度
- `name` 和 `description`：使用 `ik_max_word` 分词的 text 字段

## 10. 典型搜索流程示例

以查询 `查询A企业的采购订单` 为例：

| 步骤 | 节点 | 执行内容 | 主要产出 |
|---|---|---|---|
| 1 | `auth` | 当前鉴权为占位实现，直接通过 | `auth_passed=True` |
| 2 | `intent_recognition` | 命中“查询”触发自然语言搜索，同时识别“采购”对象类型 | `query_type=NATURAL_LANGUAGE`、`object_types=[PURCHASE_ORDER]` |
| 3 | `dispatch_by_query_type` | 条件路由到自然语言搜索节点 | 无 |
| 4 | `natural_language_agent` | 调用 LLM 生成 ES DSL；追加对象类型过滤；搜索 `ai_agent_search_*` | `candidate_documents`、`final_documents`、`total` |
| 5 | `rag_answer_generator` | 将最终文档格式化为上下文并调用 LLM | `answer` |
| 6 | `END` | 工作流结束，FastAPI 或 CLI 输出结果 | `SearchResponse` |

返回结果同时包含结构化文档和自然语言回答：

```json
{
  "query": "查询A企业的采购订单",
  "query_type": "natural_language",
  "documents": [
    {
      "doc_id": "po-001",
      "name": "采购订单202608241349",
      "encoding": "126325483658",
      "object_type": "purchase_order"
    }
  ],
  "total": 1,
  "answer": "根据检索结果，A企业相关采购订单为采购订单202608241349，编码为126325483658。",
  "cache_hit": false
}
```

## 11. 当前实现说明

阅读或运行当前版本时，需要留意以下实现细节：

- 鉴权节点恒返回通过，尚未接入 SSO 或权限中心；当前鉴权短路位于意图识别后的 `dispatch_by_query_type` 中。接入真实鉴权后，建议按 5.1 节把判断前移到 `auth` 后的条件边。
- 对 HTTP 入口，认证失败应在 FastAPI 依赖或网关层返回 `401/403`；图内 `auth` 节点适合作为工作流内部的权限校验或统一兜底。不要直接信任请求体中的 `user_id`。
- 意图识别完全依靠规则，不调用大模型。
- RAG 节点不改变排序结果；只要存在最终文档，当前流程就会调用大模型生成回答。
- 意图缓存只在垂直搜索分支写入，未真正跳过识别步骤；Redis 配置目前是预留项。
- MCP 工具管理器可独立使用，但尚未接入 LangGraph 节点。
- 默认导入脚本写入 `ai_agent_search_all`，垂直搜索节点查询对象子索引，两者需要额外对齐。
- `filters` 字段已进入请求和状态模型，但搜索节点尚未使用；`page`、`page_size` 目前主要在垂直搜索中生效。
- NL2DSL 只在模型返回内容无法解析为 JSON 时回退到本地 DSL；模型请求本身抛出的异常尚未捕获。

后续增加合同、发票、物料等其他对象时，可以按以下顺序扩展：

1. 在 `SearchObjectType` 中增加对象枚举。
2. 在 `_VERTICAL_KEYWORDS`、NL2DSL Prompt 和示例数据中补充字段与关键词。
3. 为对象建立对应索引，或者在统一索引上使用 `object_type` 过滤。
