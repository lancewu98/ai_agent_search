from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class QueryType(str, Enum):
    """搜索请求的路由类型，决定走哪条 Agent 分支。"""
    ENCODING = "encoding"
    VERTICAL_SEARCH = "vertical_search"
    NATURAL_LANGUAGE = "natural_language"
    KEYWORD_FALLBACK = "keyword_fallback"


class SearchObjectType(str, Enum):
    """业务搜索对象类型，对应 ES 子索引维度。"""
    PURCHASE_ORDER = "purchase_order"
    SUPPLY_ORDER = "supply_order"
    UNKNOWN = "unknown"


class IntentType(str, Enum):
    """意图识别结果类型，由 intent_recognition_agent 产出。"""
    QUERY_BY_ENCODING = "query_by_encoding"
    QUERY_BY_CONDITION = "query_by_condition"
    QUERY_BY_NATURAL_LANGUAGE = "query_by_natural_language"
    MULTI_INTENT = "multi_intent"


class SearchDocument(BaseModel):
    """搜索命中的单条文档实体，贯穿整个搜索链路。"""
    doc_id: str
    name: str
    encoding: str
    description: str
    object_type: SearchObjectType
    score: float = 0.0
    source: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchIntent(BaseModel):
    """意图识别的槽位结构，包含意图类型、目标对象和提取的槽位信息。"""
    intent_type: IntentType
    search_object: SearchObjectType = SearchObjectType.UNKNOWN
    slots: dict[str, Any] = Field(default_factory=dict)
    raw_query: str = ""


class RecallResult(BaseModel):
    """单路召回（keyword / vector）的返回结果。"""
    source: str
    documents: list[SearchDocument] = Field(default_factory=list)
    total_hits: int = 0


class SearchRequest(BaseModel):
    """HTTP 搜索请求入参（FastAPI 端点）。"""
    query: str
    user_id: str
    session_id: str
    page: int = 1
    page_size: int = 10
    filters: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    """HTTP 搜索响应体，包含路由类型、意图、文档列表和 RAG 回答。"""
    query: str
    query_type: QueryType
    intents: list[SearchIntent] = Field(default_factory=list)
    documents: list[SearchDocument] = Field(default_factory=list)
    total: int = 0
    page: int = 1
    page_size: int = 10
    answer: str = ""
    cache_hit: bool = False
