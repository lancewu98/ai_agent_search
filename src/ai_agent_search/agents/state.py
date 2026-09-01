from typing import Any

from typing_extensions import TypedDict

from ai_agent_search.core.models import IntentType, QueryType, SearchDocument, SearchIntent, SearchObjectType


class SearchState(TypedDict, total=False):
    query: str
    user_id: str
    session_id: str
    page: int
    page_size: int
    filters: dict[str, Any]
    query_type: QueryType
    intents: list[SearchIntent]
    candidate_documents: list[SearchDocument]
    final_documents: list[SearchDocument]
    answer: str
    total: int
    cache_hit: bool
    search_objects: list[str]
    encoding_match: SearchObjectType | None
    object_types: list[SearchObjectType]
    auth_passed: bool
    error: str | None
