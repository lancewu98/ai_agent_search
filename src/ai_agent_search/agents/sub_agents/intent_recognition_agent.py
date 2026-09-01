import re

from ai_agent_search.agents.state import SearchState
from ai_agent_search.cache.intent_cache import intent_cache_get, intent_cache_set
from ai_agent_search.core.models import IntentType, QueryType, SearchIntent, SearchObjectType

_NATURAL_LANGUAGE_PATTERN = re.compile(
    r"查询|搜索|查找|显示|列出|找|是什么|有哪些|多少|哪[个些里]"
)
_ENCODING_PATTERN = re.compile(r"^\d{6,20}$")
_VERTICAL_KEYWORDS = {
    SearchObjectType.PURCHASE_ORDER: ["采购订单", "采购"],
    SearchObjectType.SUPPLY_ORDER: ["供应订单", "供应"],
}


def _detect_encoding(query: str) -> str | None:
    query = query.strip()
    if _ENCODING_PATTERN.match(query):
        return query
    return None


def _detect_vertical_search(query: str) -> tuple[SearchObjectType, dict] | None:
    for obj_type, keywords in _VERTICAL_KEYWORDS.items():
        for keyword in keywords:
            if keyword in query:
                return obj_type, {"keyword": keyword}
    return None


def _is_natural_language(query: str) -> bool:
    return bool(_NATURAL_LANGUAGE_PATTERN.search(query))


async def intent_recognition_agent(state: SearchState) -> dict:
    query = state["query"]
    user_id = state["user_id"]
    session_id = state["session_id"]

    cached = intent_cache_get(query, user_id, session_id)
    cache_hit = cached is not None

    encoding = _detect_encoding(query)
    if encoding:
        intents = [
            SearchIntent(
                intent_type=IntentType.QUERY_BY_ENCODING,
                search_object=SearchObjectType.UNKNOWN,
                slots={"encoding": encoding},
                raw_query=query,
            )
        ]
        return {
            "query_type": QueryType.ENCODING,
            "intents": intents,
            "cache_hit": False,
        }

    vertical_result = _detect_vertical_search(query)
    if vertical_result and not _is_natural_language(query):
        obj_type, slots = vertical_result
        intents = [
            SearchIntent(
                intent_type=IntentType.QUERY_BY_CONDITION,
                search_object=obj_type,
                slots=slots,
                raw_query=query,
            )
        ]
        intent_cache_set(query, user_id, session_id, [obj_type.value])
        return {
            "query_type": QueryType.VERTICAL_SEARCH,
            "intents": intents,
            "search_objects": [obj_type.value],
            "cache_hit": cache_hit,
        }

    if _is_natural_language(query):
        intents = [
            SearchIntent(
                intent_type=IntentType.QUERY_BY_NATURAL_LANGUAGE,
                search_object=SearchObjectType.UNKNOWN,
                slots={"query_text": query},
                raw_query=query,
            )
        ]

        if vertical_result:
            obj_type, _ = vertical_result
            intents[0].search_object = obj_type
            return {
                "query_type": QueryType.NATURAL_LANGUAGE,
                "intents": intents,
                "object_types": [obj_type],
                "cache_hit": cache_hit,
            }

        return {
            "query_type": QueryType.NATURAL_LANGUAGE,
            "intents": intents,
            "cache_hit": cache_hit,
        }

    return {
        "query_type": QueryType.KEYWORD_FALLBACK,
        "intents": [
            SearchIntent(
                intent_type=IntentType.QUERY_BY_CONDITION,
                slots={"keyword": query},
                raw_query=query,
            )
        ],
        "cache_hit": cache_hit,
    }
