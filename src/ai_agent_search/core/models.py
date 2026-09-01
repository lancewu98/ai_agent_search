from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class QueryType(str, Enum):
    ENCODING = "encoding"
    VERTICAL_SEARCH = "vertical_search"
    NATURAL_LANGUAGE = "natural_language"
    KEYWORD_FALLBACK = "keyword_fallback"


class SearchObjectType(str, Enum):
    PURCHASE_ORDER = "purchase_order"
    SUPPLY_ORDER = "supply_order"
    UNKNOWN = "unknown"


class IntentType(str, Enum):
    QUERY_BY_ENCODING = "query_by_encoding"
    QUERY_BY_CONDITION = "query_by_condition"
    QUERY_BY_NATURAL_LANGUAGE = "query_by_natural_language"
    MULTI_INTENT = "multi_intent"


class SearchDocument(BaseModel):
    doc_id: str
    name: str
    encoding: str
    description: str
    object_type: SearchObjectType
    score: float = 0.0
    source: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchIntent(BaseModel):
    intent_type: IntentType
    search_object: SearchObjectType = SearchObjectType.UNKNOWN
    slots: dict[str, Any] = Field(default_factory=dict)
    raw_query: str = ""


class RecallResult(BaseModel):
    source: str
    documents: list[SearchDocument] = Field(default_factory=list)
    total_hits: int = 0


class SearchRequest(BaseModel):
    query: str
    user_id: str
    session_id: str
    page: int = 1
    page_size: int = 10
    filters: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    query: str
    query_type: QueryType
    intents: list[SearchIntent] = Field(default_factory=list)
    documents: list[SearchDocument] = Field(default_factory=list)
    total: int = 0
    page: int = 1
    page_size: int = 10
    answer: str = ""
    cache_hit: bool = False
