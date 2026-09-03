import re

from ai_agent_search.agents.state import SearchState
from ai_agent_search.cache.intent_cache import intent_cache_get, intent_cache_set
from ai_agent_search.core.models import IntentType, QueryType, SearchIntent, SearchObjectType

# 自然语言疑问词正则：包含这些词时判定为自然语言查询
_NATURAL_LANGUAGE_PATTERN = re.compile(
    r"查询|搜索|查找|显示|列出|找|是什么|有哪些|多少|哪[个些里]"
)
# 编码精确匹配：纯数字 6~20 位
_ENCODING_PATTERN = re.compile(r"^\d{6,20}$")
# 垂直搜索关键词映射：业务关键词 → 对象类型
_VERTICAL_KEYWORDS = {
    SearchObjectType.PURCHASE_ORDER: ["采购订单", "采购"],
    SearchObjectType.SUPPLY_ORDER: ["供应订单", "供应"],
}


def _detect_encoding(query: str) -> str | None:
    """检测查询是否为纯数字编码，是则返回编码字符串。"""
    query = query.strip()
    if _ENCODING_PATTERN.match(query):
        return query
    return None


def _detect_vertical_search(query: str) -> tuple[SearchObjectType, dict] | None:
    """检测查询是否命中垂直业务关键词（采购/供应），返回对象类型和匹配的关键词槽位。"""
    for obj_type, keywords in _VERTICAL_KEYWORDS.items():
        for keyword in keywords:
            if keyword in query:
                return obj_type, {"keyword": keyword}
    return None


def _is_natural_language(query: str) -> bool:
    """检测查询是否包含自然语言疑问词。"""
    return bool(_NATURAL_LANGUAGE_PATTERN.search(query))


async def intent_recognition_agent(state: SearchState) -> dict:
    """
    意图识别节点：按优先级逐层判断查询类型（纯规则，不调用 LLM，延迟毫秒级）。
    优先级：编码精确 > 垂直条件 > 自然语言 > 关键词兜底
    """
    query = state["query"]
    user_id = state["user_id"]
    session_id = state["session_id"]

    # 查询意图缓存
    cached = intent_cache_get(query, user_id, session_id)
    cache_hit = cached is not None

    # 优先级 1：纯数字编码 → 精确查询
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

    # 检测垂直关键词和自然语言（后续分支共用）
    vertical_result = _detect_vertical_search(query)

    # 优先级 2：命中垂直关键词 且 不含自然语言疑问词 → 垂直条件搜索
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
        # 写入意图缓存，供后续相同请求复用
        intent_cache_set(query, user_id, session_id, [obj_type.value])
        return {
            "query_type": QueryType.VERTICAL_SEARCH,
            "intents": intents,
            "search_objects": [obj_type.value],
            "cache_hit": cache_hit,
        }

    # 优先级 3：含自然语言疑问词 → 自然语言搜索（LLM 生成 DSL）
    if _is_natural_language(query):
        intents = [
            SearchIntent(
                intent_type=IntentType.QUERY_BY_NATURAL_LANGUAGE,
                search_object=SearchObjectType.UNKNOWN,
                slots={"query_text": query},
                raw_query=query,
            )
        ]

        # 同时命中垂直关键词时，将对象类型传递给下游做过滤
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

    # 优先级 4：以上都不满足 → 关键词兜底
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
