# ai-agent-search — 基于 LangGraph 的企业级 AI 智能搜索 Agent 平台

> Java 开发者视角：可以把 ai-agent-search 理解为一个**编排化的微服务搜索引擎**。
> 整个系统相当于把「权限校验 → 意图识别 → 路由分发 → 多路召回 → 重排序 → RAG 回答」这条传统搜索链路里的每个步骤，
> 都做成了可插拔的 **Agent 节点**，由 LangGraph（类似工作流引擎 / Saga 协调器）按 DAG 图调度执行，
> 再通过 Elasticsearch（类似带向量索引的 MySQL + 全文索引）落地存储与检索。

---

## 目录

- [1. 功能概述](#1-功能概述)
- [2. 技术栈](#2-技术栈)
- [3. 项目结构](#3-项目结构)
- [4. 核心架构](#4-核心架构)
  - [4.1 工作流 DAG 图](#41-工作流-dag-图)
  - [4.2 搜索请求类型与路由策略](#42-搜索请求类型与路由策略)
  - [4.3 多路召回 + 重排序](#43-多路召回--重排序)
- [5. 核心模块详解](#5-核心模块详解)
  - [5.1 数据模型 (core/models)](#51-数据模型-coremodels)
  - [5.2 工作流状态 (agents/state)](#52-工作流状态-agentsstate)
  - [5.3 Agent 子模块](#53-agent-子模块)
  - [5.4 检索层 (retrieval)](#54-检索层-retrieval)
  - [5.5 向量嵌入 (embeddings)](#55-向量嵌入-embeddings)
  - [5.6 重排序 (ranking)](#56-重排序-ranking)
  - [5.7 RAG 回答生成 (rag)](#57-rag-回答生成-rag)
  - [5.8 缓存 (cache)](#58-缓存-cache)
  - [5.9 MCP 工具集成 (mcp)](#59-mcp-工具集成-mcp)
  - [5.10 配置 (config)](#510-配置-config)
- [6. 快速开始](#6-快速开始)
  - [6.1 环境要求](#61-环境要求)
  - [6.2 安装依赖](#62-安装依赖)
  - [6.3 配置 `.env`](#63-配置-env)
  - [6.4 启动 Elasticsearch](#64-启动-elasticsearch)
  - [6.5 索引示例数据](#65-索引示例数据)
  - [6.6 命令行测试](#66-命令行测试)
  - [6.7 启动 API 服务](#67-启动-api-服务)
- [7. 数据格式说明](#7-数据格式说明)
- [8. 典型搜索流程示例](#8-典型搜索流程示例)

---

## 1. 功能概述

ai-agent-search 是一套面向企业采购/供应订单场景的 **多模态智能搜索系统**，具备以下能力：

| 能力 | 说明 | 典型输入示例 |
|---|---|---|
| 🔢 **编码精确查询** | 纯数字（6~20 位）走编码精确匹配，毫秒级返回 | `126325485758` |
| 🗂️ **垂直条件搜索** | 识别出「采购订单」「供应订单」等业务关键词后，定向到对应子索引检索 | `采购订单` |
| 💬 **自然语言搜索** | 用户用口语描述，先经 LLM 转 ES DSL，再做混合检索；失败时回退到关键词+向量混合 | `查询A企业的钢铁基体采购订单` |
| 🔁 **关键词兜底** | 无法归类的查询走「关键词 BM25 + 向量语义」并行召回 → 合并去重 → BM25 重排 | `1440 基体` |
| 🤖 **RAG 智能回答** | 基于检索到的文档，调用大模型生成结构化自然语言答案 | （所有类型均会生成） |
| 🧠 **意图缓存** | 同一 query + user + session 的意图识别结果复用，减少 LLM 调用 | — |
| 🔌 **MCP 工具框架** | 预留 Model Context Protocol 服务接入层，可扩展外部工具（ERP/数据库等） | — |
| 🌐 **FastAPI HTTP 接口** | 提供 `/search` 和 `/health` 端点，方便接入前端或上游网关 | — |

---

## 2. 技术栈

| 分类 | 技术选型 | 对应 Java 类比 |
|---|---|---|
| 工作流编排 | **LangGraph 0.2+** | 类似 Camunda / Activiti 工作流引擎 + Saga 编排器 |
| 大模型接入 | **LangChain + langchain-openai** | 类似 OpenAI Java SDK + 策略模式封装 |
| 向量嵌入 | **sentence-transformers (text2vec-base-chinese)** | 类似 HuggingFace Transformers Java 绑定 |
| 检索引擎 | **Elasticsearch 8.x**（混合搜索：倒排 + KNN 向量） | 类似 MySQL + Lucene + 向量插件 (如 Milvus) 合体 |
| 重排序 | **rank-bm25 + jieba** | 类似自定义 QueryRescorer 插件 |
| 中文分词 | **jieba 0.42+** (本地重排) / IK Analyzer (ES 索引层) | 类似 HanLP / IK Analyzer |
| API 服务 | **FastAPI + uvicorn** | 类似 Spring Boot WebFlux + Netty |
| 数据校验 | **Pydantic 2.0+** | 类似 Jakarta Bean Validation (JSR 380) |
| 配置管理 | **pydantic-settings + dotenv** | 类似 `@ConfigurationProperties` + `application.yml` |
| 设置分发 | **MCP (Model Context Protocol)** | 类似 SPI 可插拔外部服务发现框架 |

Python 最低版本：**3.11+**（用到了 `TypedDict total=False`、`str | None` 等新式类型语法）。

---

## 3. 项目结构

```
ai-agent-search/
├── pyproject.toml                      # 项目元数据 + 依赖 + Ruff 规则
├── .env / .env.example                 # 环境变量（LLM Key、ES 账号等）
│
├── data/
│   └── sample_data.json                # 示例订单数据（3 条：2 采购 + 1 供应）
│
├── src/ai_agent_search/
│   ├── __init__.py
│   ├── __main__.py                     # CLI 入口：python -m ai_agent_search "xxx"
│   ├── main.py                         # FastAPI 入口：uvicorn ai_agent_search.main:app
│   ├── config.py                       # 全局 Settings (ES / LLM / Embedding / Search ...)
│   │
│   ├── core/                           # 📦 领域模型层（类似 Java domain 层）
│   │   └── models.py                   #   QueryType / SearchObjectType / SearchDocument / Intent / Request / Response
│   │
│   ├── agents/                         # 🧠 工作流层（LangGraph 编排的核心）
│   │   ├── state.py                    #   SearchState TypedDict（整条链路的上下文状态）
│   │   ├── graph.py                    #   构建 + 编译 LangGraph StateGraph
│   │   ├── coordinator.py              #   路由分发器 dispatch_by_query_type + RAG 生成节点
│   │   └── sub_agents/                 #   7 个节点实现（每个文件 = 一个图节点）
│   │       ├── auth_agent.py               # 鉴权节点（当前占位：永真）
│   │       ├── intent_recognition_agent.py # 意图识别 + QueryType 分类
│   │       ├── encoding_search_agent.py    # 编码精确检索
│   │       ├── vertical_search_agent.py    # 垂直条件检索
│   │       ├── natural_language_agent.py   # 自然语言 DSL + BM25 检索
│   │       └── keyword_fallback_agent.py   # 关键词+向量并行召回+重排
│   │
│   ├── retrieval/                      # 🔍 检索层（类似 Java DAO/Repository 层）
│   │   ├── __init__.py                 #   parse_es_hits() 公共函数：ES Hits → SearchDocument 列表
│   │   ├── es_client.py                #   AsyncElasticsearch 单例 + search/close 封装
│   │   ├── keyword_recall.py           #   multi_match 关键词召回
│   │   ├── vector_recall.py            #   knn dense_vector 向量召回
│   │   ├── recall_merger.py            #   并行召回 + 去重合并 + 分数排序
│   │   └── nl2dsl.py                   #   【LLM 调用】自然语言 → Elasticsearch DSL
│   │
│   ├── embeddings/                     # 🧮 向量嵌入层
│   │   └── embedding_service.py        #   SentenceTransformer 单例，encode_query / encode_documents
│   │
│   ├── ranking/                        # 📊 重排层（第二阶段精排）
│   │   └── bm25_reranker.py            #   jieba 分词 + BM25Okapi 精排 top_k
│   │
│   ├── rag/                            # 💭 RAG 回答层
│   │   └── rag_generator.py            #   【LLM 调用】基于检索文档生成自然语言回答
│   │
│   ├── cache/                          # 💾 缓存层
│   │   └── intent_cache.py             #   内存 MD5 Key → 意图识别结果（可换 Redis）
│   │
│   ├── data/                           # 📥 数据导入工具
│   │   └── index_data.py               #   读取 sample_data → 编码向量 → 写 ES 索引
│   │
│   └── mcp/                            # 🔌 MCP 工具接入（预留扩展点）
│       └── mcp_tools.py                #   MCPToolManager：注册 stdio server / call_tool
│
└── tests/
    ├── __init__.py
    └── test_intent_recognition.py      # 意图识别单元测试
```

---

## 4. 核心架构

### 4.1 工作流 DAG 图

所有请求统一通过 [graph.py](src/ai_agent_search/agents/graph.py) 构建的 LangGraph StateGraph 流转：

```
 ┌──────────┐
 │  START   │
 └────┬─────┘
      ▼
 ┌──────────┐     (auth_passed==False ───────┐
 │   auth   │─────────────────────────────────┼──► END
 └────┬─────┘                                 │
      ▼                                       │
 ┌────────────────────┐                       │
 │ intent_recognition │ 识别出 QueryType       │
 └───────┬────────────┘                       │
         │ dispatch_by_query_type             │
   ┌─────┼────────────┬──────────────┐        │
   ▼     ▼            ▼              ▼        │
┌──────┐ ┌─────────┐ ┌──────────────┐ ┌──────────────┐
│编码查│ │垂直搜索 │ │ 自然语言搜索  │ │关键词兜底    │
│  询  │ │ (条件)  │ │  (NL→DSL)    │ │ (并行+重排)  │
└──┬───┘ └────┬────┘ └──────┬───────┘ └──────┬───────┘
   └──────────┴──────────────┴────────────────┘
                       ▼
              ┌─────────────────┐
              │   rag_answer    │ 基于 final_documents 生成自然语言答案
              └────────┬────────┘
                       ▼
                    ┌──────┐
                    │ END  │
                    └──────┘
```

LangGraph 相比传统 if-else 链路的优势（类比 Java）：
- **状态统一**：所有节点共享一个 `SearchState` TypedDict，类似把 `HttpServletRequest` + 业务 Context 合并成一个可序列化 DTO，每个节点只写自己关心的字段；
- **可观测**：天然支持 LangSmith Tracing，每个节点的输入/输出都可追踪，等价于给每条链路都加了 Zipkin/Micrometer 埋点；
- **可扩展**：加新的查询类型 = 新建一个 sub_agent 文件 + 在 dispatch map 加一行，不需要改 if-else 主干。

### 4.2 搜索请求类型与路由策略

路由逻辑全部集中在 [intent_recognition_agent.py](src/ai_agent_search/agents/sub_agents/intent_recognition_agent.py) + [coordinator.py](src/ai_agent_search/agents/coordinator.py)，判断优先级从上到下：

| 优先级 | QueryType | 触发条件 | 走哪个 Agent |
|---|---|---|---|
| 1️⃣ 最高 | `ENCODING` | 输入匹配 `^\d{6,20}$`（纯数字 6-20 位） | `encoding_search_agent`：`term` 精确查 `encoding` 字段，size=1 |
| 2️⃣ | `VERTICAL_SEARCH` | 命中「采购/采购订单」或「供应/供应订单」关键词 **且** 不含自然语言疑问词 | `vertical_search_agent`：定向索引 `ai_agent_search_{purchase_order/supply_order}` + bool filter |
| 3️⃣ | `NATURAL_LANGUAGE` | 含「查询/搜索/显示/是什么/有哪些」等自然语言触发词 | `natural_language_agent`：首选 LLM 生成 DSL，失败回退 multi_match |
| 4️⃣ 兜底 | `KEYWORD_FALLBACK` | 以上都不满足 | `keyword_fallback_agent`：关键词 + 向量**并行召回** → 合并 → BM25 重排 |

> 类比 Java：这相当于 `HandlerInterceptor` 链或 `@Order` 策略链，只是把策略做成了 LangGraph 里的条件边。

### 4.3 多路召回 + 重排序

ai-agent-search 用经典「**粗排 → 精排**」两阶段：

```
用户 Query
    │
    ├──► keyword_recall  (ES multi_match BM25倒排，name^3 / description^2 / encoding)
    │       │ top_k_recall=50
    └──► vector_recall   (ES knn dense_vector 余弦相似度，768维 sentence-transformers)
            │ top_k_recall=50
            ▼
    recall_merger.parallel_recall
         ├─ 按 doc_id 去重（相同 doc_id 取 max(score)，source 标记 "+" 合并）
         └─ 按 score 倒序
            ▼
    candidate_documents (≤50)
            │
            ▼  若 > top_k_rerank(10)
    BM25Reranker.rerank   (jieba 分词 + BM25Okapi 对文档标题+描述重新打分)
            │ top_k_rerank=10
            ▼
    final_documents  →  rag_answer_generator  (LLM 总结)
```

这种架构在企业搜索里非常典型：**ES 负责用倒排/向量快速把 10^6 条文档压到 50 条（粗排），再用更精细但更慢的本地算法砍到 10 条（精排）**，最后喂给最贵的大模型生成答案（避免浪费 token）。

---

## 5. 核心模块详解

### 5.1 数据模型 (core/models)

定义在 [models.py](src/ai_agent_search/core/models.py)，全部是 Pydantic BaseModel（类比 Java 的 DTO + @Valid 注解）。

#### 枚举类

```python
QueryType          # 4 种查询类型：encoding / vertical_search / natural_language / keyword_fallback
SearchObjectType   # 2 种业务对象：purchase_order (采购订单) / supply_order (供应订单) / unknown
IntentType         # 4 种意图：query_by_encoding / query_by_condition / query_by_natural_language / multi_intent
```

#### 数据结构

| 类 | 作用 | 关键字段 |
|---|---|---|
| `SearchDocument` | 搜索命中的一条文档（贯穿全链路的核心实体） | `doc_id` / `name` / `encoding` / `description` / `object_type` / `score` / `source` / `metadata` |
| `SearchIntent`   | 意图识别的槽位结果 | `intent_type` / `search_object` / `slots: dict` / `raw_query` |
| `RecallResult`   | 单路召回的返回（keyword 或 vector） | `source` / `documents` / `total_hits` |
| `SearchRequest`  | HTTP 请求入参（FastAPI） | `query` / `user_id` / `session_id` / `page` / `page_size` / `filters` |
| `SearchResponse` | HTTP 响应体（FastAPI） | `query_type` / `intents[]` / `documents[]` / `total` / `answer` / `cache_hit` |

### 5.2 工作流状态 (agents/state)

[SearchState](src/ai_agent_search/agents/state.py) 是一个 `TypedDict(total=False)`，**LangGraph 所有节点共享**：

```
SearchState:
├── 输入区（来自请求）
│   ├── query: str                     # 原始查询串
│   ├── user_id / session_id: str      # 会话标识（也用于 cache key）
│   ├── page / page_size: int          # 分页
│   └── filters: dict                  # 扩展过滤条件
│
├── 意图识别节点产出
│   ├── query_type: QueryType          # 路由决策依据
│   ├── intents: list[SearchIntent]    # 识别出的意图+槽位
│   ├── object_types: list[SearchObjectType]  # 垂直搜索时传递给下游
│   └── cache_hit: bool                # 是否命中了意图缓存
│
├── 检索节点产出
│   ├── candidate_documents: list[SearchDocument]  # 粗排合并结果
│   ├── final_documents: list[SearchDocument]      # 精排后结果（≤10）
│   ├── total: int                                  # 总命中数
│   └── encoding_match: SearchObjectType           # 编码精确查的对象类型
│
├── 鉴权 / 错误
│   ├── auth_passed: bool             # auth 节点产出（目前恒 True）
│   └── error: str | None
│
└── RAG 节点产出
    └── answer: str                   # 自然语言回答
```

> Java 类比：这相当于一个 Spring Web 请求的 `RequestAttributes` + Handler 之间透传的 DTO 合集，但用 TypedDict 保证了字段有类型，同时又不用 `new` 出来（符合 Python 习惯）。

### 5.3 Agent 子模块

每个 `sub_agents/*.py` 里都只有一个同名 async 函数，返回 `dict`（会被 LangGraph 自动 merge 进 `SearchState`）。

| 文件 | 函数签名 | 做什么 | 产出 state 字段 |
|---|---|---|---|
| [auth_agent.py](src/ai_agent_search/agents/sub_agents/auth_agent.py) | `auth_agent(state)` | 当前占位，恒返回通过；可替换为对接企业 SSO / 权限中心 | `auth_passed=True` |
| [intent_recognition_agent.py](src/ai_agent_search/agents/sub_agents/intent_recognition_agent.py) | `intent_recognition_agent(state)` | 正则 + 关键词 3 层判断 + 内存 cache；**不走 LLM**（纯规则，延迟毫秒级） | `query_type` / `intents[]` / `object_types[]` / `cache_hit` |
| [encoding_search_agent.py](src/ai_agent_search/agents/sub_agents/encoding_search_agent.py) | `encoding_search_agent(state)` | `term` 查询 `encoding` 字段，最多 1 条，score 硬编码 1.0 | `final_documents[0..1]` / `total` / `encoding_match` |
| [vertical_search_agent.py](src/ai_agent_search/agents/sub_agents/vertical_search_agent.py) | `vertical_search_agent(state)` | 定向到 `ai_agent_search_{object_type}` 索引，`bool + multi_match + term filter`，支持分页 | `final_documents[]` / `total` |
| [natural_language_agent.py](src/ai_agent_search/agents/sub_agents/natural_language_agent.py) | `natural_language_agent(state)` | 首选 `nl_to_dsl()` LLM 出 DSL；否则 fallback 到本地 `multi_match`。候选超阈值则本地 BM25 重排 | `candidate_documents[]` / `final_documents[]` / `total` |
| [keyword_fallback_agent.py](src/ai_agent_search/agents/sub_agents/keyword_fallback_agent.py) | `keyword_fallback_agent(state)` | 并行调用 `parallel_recall`（关键词+向量）→ 合并去重 → BM25 重排；兜底能力最强 | 同上 |

### 5.4 检索层 (retrieval)

#### `__init__.py` — 公共工具：`parse_es_hits()`

把 ES `hits` 数组统一转换成 `list[SearchDocument]`。原来在 keyword_recall / vector_recall / 4 个 agent 里各自重复写了一份，**现已抽取为公共函数**，避免了 6 份逻辑完全相同的代码。

#### es_client.py — AsyncElasticsearch 单例

[es_client.py](src/ai_agent_search/retrieval/es_client.py)

- `get_es_client()`：懒加载单例，全局共享同一个连接池；
- `close_es_client()`：显式关闭（CLI 在 run_cli 结束时调用，FastAPI 在 lifespan 的 yield 后调用），解决之前 `Unclosed client session` 警告。
- `search(index, body, from_, size)`：薄封装，直接返回 `response.body`。

> ⚠️ 客户端版本要求 `elasticsearch[async] >=8.0,<9.0`。9.x 默认请求头 `compatible-with=9` 会被 ES 8.x 服务器拒绝（`media_type_header_exception`）。已在 `pyproject.toml` 锁上限。

#### keyword_recall.py — 关键词倒排召回

[keyword_recall.py](src/ai_agent_search/retrieval/keyword_recall.py)

```
multi_match:
  query: <用户输入>
  fields: [name^3, description^2, encoding]   # 权重：名称 3x，描述 2x，编码 1x
  type: best_fields
  operator: or
(可选) must term: object_type = <purchase_order/supply_order>
```

返回 `RecallResult(source="keyword")`。

#### vector_recall.py — 向量语义召回

[vector_recall.py](src/ai_agent_search/retrieval/vector_recall.py)

```
knn:
  field: embedding                        # dense_vector, 768维, cosine
  query_vector: encode_query(query)       # sentence-transformers 模型
  k: 50
  num_candidates: 500                     # 10x k，HNSW 精度与速度折中
(可选) filter: term object_type = ...
```

返回 `RecallResult(source="vector")`。

> 💡 代码优化：已修复 KNN body 被**重复构造两次**的冗余问题（原先写了 `knn_query` 变量后又在 `body` 里硬编码了一份），现在统一构造 `knn_body` 一份后直接引用，逻辑更清晰。

#### recall_merger.py — 并行召回 + 合并

[recall_merger.py](src/ai_agent_search/retrieval/recall_merger.py)

- `enable_parallel_recall=True`（默认）→ `asyncio.gather` 同时发 keyword + vector 两路；
- **去重策略**：按 `doc_id` 合并，重复时 `score=max`，`source` 用 `+` 拼接（如 `"keyword+vector"`），可以直观看到哪些文档是两路都命中的；
- 合并后按 score 全局排序，截断到 `top_k_recall=50`。

#### nl2dsl.py — 自然语言 → ES DSL（LLM）

[nl2dsl.py](src/ai_agent_search/retrieval/nl2dsl.py)

这是 ai-agent-search 里第一个 **调用大模型** 的地方：

- **System Prompt** 里把 2 种对象类型、6 个字段、DSL 规则（match/match_phrase/term/bool...）列清楚，要求返回 JSON；
- 请求时指定 `model_kwargs={"response_format": {"type": "json_object"}}`，让模型强制输出合法 JSON；
- **Fallback 保护**：如果 LLM 返回格式炸了/调用失败，`except` 里直接走正则 `_parse_object_type_from_query()` + 本地 `build_keyword_dsl()`，保证链路永不中断。

> 类比 Java：这就像在策略模式里，LLM 是「首选高级策略」，而 `build_keyword_dsl` 是「default 保底策略」，外面永远有 try-catch 保证降级。

### 5.5 向量嵌入 (embeddings)

[embedding_service.py](src/ai_agent_search/embeddings/embedding_service.py)

单例模式加载 HuggingFace 开源中文模型：

```
model_name = "shibing624/text2vec-base-chinese"     # 768 维中文句向量
device     = "cpu"                                   # MacBook 无 GPU 默认 CPU
normalize_embeddings = True                          # 让 cosine = dot_product
```

两个对外方法：
- `encode_query(query) -> np.ndarray`：单句；
- `encode_documents(texts) -> np.ndarray`：批量；索引时调用。

**索引时文本拼接规则**（见 index_data.py）：
```python
text = f"{doc['name']} {doc['description']} {doc.get('enterprise', '')} {doc.get('material', '')}"
```
把结构化字段平铺成一句话再编码，语义信息更全。

### 5.6 重排序 (ranking)

[bm25_reranker.py](src/ai_agent_search/ranking/bm25_reranker.py)

为什么需要重排？ES 的 BM25 分数是**索引级全局 IDF 算出来的**，但粗排候选只有 50 条了，这时本地对「候选小集合」重新算 BM25 + **本地 jieba 搜索引擎分词**，可以更贴近真实语义。

流程：
1. BM25Reranker 初始化：对候选 `{name} {description}` 文本逐条 `jieba.cut_for_search` 分词 → 建 `BM25Okapi` 索引；
2. `rerank(query, top_k=10)`：对 query 同样分词 → 算每个候选的 BM25 分数 → 取 top_k 索引和新分数；
3. keyword_fallback 里把新 score 塞回去（这里原代码用了 `doc | {"score": score}` Pydantic dict merge，是 2.0+ 的惯用写法）。

### 5.7 RAG 回答生成 (rag)

[rag_generator.py](src/ai_agent_search/rag/rag_generator.py)

第二个 LLM 调用点，流程：
1. 把 `final_documents[]` 格式化成 `[{i}] 名称/编码/类型/描述` 文本块；
2. System Prompt 要求「只基于文档回答、找不到就说未找到、突出关键信息」；
3. 用户 Prompt = `查询：{query}\n\n检索到的相关文档：\n{context}`；
4. 调用 `ChatOpenAI.ainvoke`，返回 `response.content`；
5. coordinator 里再包一层：没文档时直接返回模板文本，**省一次 LLM 调用**。

### 5.8 缓存 (cache)

[intent_cache.py](src/ai_agent_search/cache/intent_cache.py)

当前是内存 dict 实现：
- Key 构造：`md5(query + user_id + session_id)`；
- Value：`list[str]` 存 search_objects；
- 只在 vertical_search 分支调用 `intent_cache_set`；

配置里已预留 `CacheConfig`，支持 Redis 切换：
```python
CacheConfig(backend="memory"|"redis", redis_host="localhost", redis_port=6379, ttl_seconds=300)
```
后端升级时只需实现对应 get/set 即可。

### 5.9 MCP 工具集成 (mcp)

[mcp_tools.py](src/ai_agent_search/mcp/mcp_tools.py)

预留了 Model Context Protocol 接入层（虽然目前图里还没接进节点），核心 API：

```python
manager = get_mcp_tool_manager()
# 注册一个 stdio 模式的 MCP Server
await manager.register_server("erp", "node", ["./erp-mcp-server.js"])
# 调用（工具名会自动加 server 前缀）
await manager.call_tool("erp.query_order", {"order_no": "12632548..."})
# 关闭
await manager.close_all()
```

未来扩展方向：在自然语言 Agent 里，当 LLM 判断需要调用 ERP 取实时数据时，可以直接把 `call_tool` 的结果并入 ES 文档一起送 RAG。

### 5.10 配置 (config)

[config.py](src/ai_agent_search/config.py) + [.env](.env.example)，所有配置 dataclass 汇总：

| 配置类 | 关键字段 | 默认 | env 覆盖 |
|---|---|---|---|
| ElasticsearchConfig | `hosts` | `["http://localhost:9200"]` | — |
|  | `username` / `password` | `elastic` / `changeme` | `ES_USERNAME` / `ES_PASSWORD` |
|  | `index_prefix` | `"ai_agent_search"` | — |
| EmbeddingConfig | `model_name` | `shibing624/text2vec-base-chinese` | — |
|  | `device` / `normalize_embeddings` | `cpu` / `True` | — |
| LLMConfig | `model` | `qwen-max` | `LLM_MODEL` |
|  | `api_key` / `base_url` | —（OpenAI 兼容接口）| `OPENAI_API_KEY` / `OPENAI_BASE_URL` |
|  | `temperature` / `max_tokens` | `0.1` / `2048` | — |
| CacheConfig | `backend` / `redis_host` / `ttl_seconds` | `memory` / `localhost:6379` / 300s | — |
| SearchConfig | `top_k_recall` / `top_k_rerank` | `50` / `10` | — |
|  | `vector_similarity_threshold` | `0.5` | — |
|  | `enable_parallel_recall` | `True` | — |

---

## 6. 快速开始

### 6.1 环境要求

- Python **3.11~3.14**（项目开发环境为 3.14）
- Elasticsearch **8.x**（已实测 8.14/8.19 客户端可通；不要用 9.x）
- （可选）IK Analyzer 插件：索引层 `name`/`description` 字段声明使用 `ik_max_word` analyzer；如不装 ES 会退回 standard，对中文效果略差
- （可选）Redis 6+：如 `cache.backend=redis`

### 6.2 安装依赖

国内用户**强烈建议先设清华源**（否则 sentence-transformers / torch 下载巨慢）：

```bash
cd ai-agent-search
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 虚拟环境（推荐）
python3 -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows

# 可编辑安装（连带 pyproject.toml 的所有依赖）
pip install -e .
```

### 6.3 配置 `.env`

```bash
cp .env.example .env
```

然后把 `.env` 里相关配置改成你自己的：
```
OPENAI_API_KEY=sk-xxxxxxxxxxxx              # OpenAI 兼容 API Key
OPENAI_BASE_URL=https://your-endpoint/v1    # OpenAI 兼容接口地址
LLM_MODEL=qwen-max                          # 模型 ID
```

默认 `LANGSMITH_TRACING=false`（如需排查链路追踪时再开启）。

### 6.4 启动 Elasticsearch

**方式 A — 手动包（最稳，国内网络友好）**

1. 浏览器下载 Apple Silicon 版：`https://artifacts.elastic.co/downloads/elasticsearch/elasticsearch-8.14.3-darwin-aarch64.tar.gz`（建议挂代理或用镜像）
2. 解压后：
```bash
cd elasticsearch-8.14.3
./bin/elasticsearch
```

**方式 B — Docker**（已装 Docker Desktop 时一行搞定）
```bash
docker run -d --name es -p 9200:9200 -p 9300:9300 \
  -e "discovery.type=single-node" \
  -e "xpack.security.enabled=false" \
  -e "ES_JAVA_OPTS=-Xms1g -Xmx1g" \
  docker.elastic.co/elasticsearch/elasticsearch:8.14.3
```

**连通性测试**：
```bash
curl -s 'http://localhost:9200/_cat/indices?v'
# 应该看到表头，而不是 Connection refused
```

### 6.5 索引示例数据

```bash
python3 -m ai_agent_search.data.index_data
```

预期输出类似：
```
Indexed 3 documents to ai_agent_search_all
```

脚本做的事：
1. 读 `data/sample_data.json`；
2. 用 sentence-transformers 把每条文档拼成字符串，encode 成 768 维向量；
3. 创建索引 `ai_agent_search_all`，字段 `embedding` 类型是 `dense_vector cosine`；
4. 逐条 `client.index(id=doc_id, document={...doc, embedding})`；
5. `indices.refresh` 立即可搜。

**要写入自己的数据**：两种方式任选——
- 直接改 `data/sample_data.json` 再重跑（同 doc_id 覆盖更新）；
- 参考 [index_data.py](src/ai_agent_search/data/index_data.py) 写单独的 import 脚本，只要字段保持 `doc_id/name/encoding/description/object_type/enterprise/material` 即可。

### 6.6 命令行测试

```bash
# 例1：编码精确查
python3 -m ai_agent_search "126325485758"

# 例2：垂直条件查
python3 -m ai_agent_search "采购订单"

# 例3：自然语言查（会调用 LLM 出 DSL）
python3 -m ai_agent_search "查询A企业的采购订单"

# 例4：关键词兜底
python3 -m ai_agent_search "1440 基体"
```

### 6.7 启动 API 服务

```bash
uvicorn ai_agent_search.main:app --host 0.0.0.0 --port 8000 --reload
```

访问：
- 健康检查：`GET  http://localhost:8000/health`
- 搜索接口：`POST http://localhost:8000/search`
```json
{
  "query": "查询A企业的采购订单",
  "user_id": "u-001",
  "session_id": "s-001",
  "page": 1,
  "page_size": 10,
  "filters": {}
}
```

返回：`SearchResponse` JSON（含 `query_type` / `intents[]` / `documents[]` / `answer` 等）。

---

## 7. 数据格式说明

`data/sample_data.json` 中每条文档结构：

```json
{
  "doc_id":       "po-001",                              // 主键（ES _id，覆盖写入以此判断）
  "name":         "采购订单202608241349",                 // 名称：权重最高，BM25 ^3
  "encoding":     "126325483658",                        // 业务编码：精确查询 & 搜索字段
  "description":  "A企业的钢铁基体采购的订单记录",         // 描述：^2
  "object_type":  "purchase_order",                      // 对象类型：purchase_order / supply_order
  "enterprise":   "A企业",                                // 企业（NL2DSL 可检索字段）
  "material":     "钢铁基体"                              // 材料（NL2DSL 可检索字段）
}
```

写入 ES 时自动多出来：
- `embedding: list[float]`（768 维向量，索引 knn）
- ES 倒排索引：`name` / `description` 用 `ik_max_word`（没装 IK 插件则 standard 英文分词）

---

## 8. 典型搜索流程示例

**输入**：`python3 -m ai_agent_search "查询A企业的采购订单"`

**执行链路（带节点编号对应 DAG）**：

| 步骤 | 节点 | 做什么 | 产出 |
|---|---|---|---|
| 1 | `auth` | 鉴权通过 | `auth_passed=True` |
| 2 | `intent_recognition` | 正则命中「查询」→ NATURAL_LANGUAGE；同时关键词命中「采购」→ 识别出 object_type=PURCHASE_ORDER | `query_type=NATURAL_LANGUAGE`, `intents=[{intent_type=QUERY_BY_NATURAL_LANGUAGE, search_object=PURCHASE_ORDER, slots={query_text}}]`, `object_types=[PURCHASE_ORDER]` |
| 3 | `dispatch` → `natural_language_search` | 条件边路由 | — |
| 4 | `natural_language_agent` | 调用 LLM `nl_to_dsl`，返回 bool must match + filter=采购；搜 `ai_agent_search_*`；命中 1 条 `po-001`；候选 ≤10 跳过 BM25 | `candidate_documents=[po-001]`, `final_documents=[po-001]`, `total=1` |
| 5 | `rag_answer_generator` | 把 final_documents 格式化成上下文，再调用 LLM 生成答案 | `answer="- **名称**：采购订单202608241349\n- **编码**：126325483658\n..."` |
| 6 | `__main__` 收尾 | 打印、调用 `close_es_client()`（解决 Unclosed 警告）| — |

**控制台最终输出**：
```
Results (1 documents):
  [purchase_order] 采购订单202608241349
    编码: 126325483658
    描述: A企业的钢铁基体采购的订单记录
    Source: nlp_dsl | Score: 0.0000

AI Answer:
根据检索到的文档，A企业的采购订单关键信息如下：
- **名称**：采购订单202608241349
- **编码**：126325483658
- **类型**：purchase_order
- **描述**：A企业的钢铁基体采购的订单记录
```

（Score=0 是因为 LLM 生成的 DSL 走了 bool filter，ES 在纯 filter 上下文不计算 BM25 分数，属正常现象；不影响命中与否。）

---

祝使用愉快！后续想扩展新的对象类型（如合同、发票、物料主数据），只需：
1. 在 `SearchObjectType` 里加枚举；
2. 在 `_VERTICAL_KEYWORDS` / NL2DSL prompt / sample_data.json 补上关键词和字段；
3. （可选）新增一个独立索引 `ai_agent_search_{object_type}` 或继续用 `ai_agent_search_all` + filter。
