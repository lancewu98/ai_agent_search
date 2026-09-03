from typing import Any

from typing_extensions import TypedDict

from ai_agent_search.core.models import QueryType, SearchDocument, SearchIntent, SearchObjectType


class SearchState(TypedDict, total=False):
    """
    LangGraph 工作流的全局共享状态。
    total=False 表示所有字段均为可选，每个节点只写入自己关心的字段。
    """
    # 请求输入
    query: str
    user_id: str
    session_id: str
    page: int
    page_size: int
    filters: dict[str, Any]

    # 意图识别节点产出
    query_type: QueryType
    intents: list[SearchIntent]
    candidate_documents: list[SearchDocument]
    final_documents: list[SearchDocument]
    answer: str
    total: int
    cache_hit: bool

    # 辅助字段
    search_objects: list[str]
    encoding_match: SearchObjectType | None
    object_types: list[SearchObjectType]
    auth_passed: bool
    error: str | None
