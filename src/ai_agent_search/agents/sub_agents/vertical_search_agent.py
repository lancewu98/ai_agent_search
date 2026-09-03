from typing import Any

from ai_agent_search.agents.state import SearchState
from ai_agent_search.config import settings
from ai_agent_search.retrieval import parse_es_hits
from ai_agent_search.retrieval.es_client import search


async def vertical_search_agent(state: SearchState) -> dict:
    """
    垂直条件搜索节点：根据意图识别的对象类型定向到对应子索引，
    使用 bool must(multi_match) + filter(term) 做加权全文检索，支持分页。
    """
    intents = state["intents"]
    if not intents:
        return {"error": "no_intent"}

    intent = intents[0]
    object_type = intent.search_object
    keyword = intent.slots.get("keyword", state["query"])
    page = state.get("page", 1)
    page_size = state.get("page_size", 10)

    # 定向到特定对象类型的子索引
    index = f"{settings.elasticsearch.index_prefix}_{object_type.value}"

    body: dict[str, Any] = {
        "query": {
            "bool": {
                "must": [
                    {
                        "multi_match": {
                            "query": keyword,
                            "fields": ["name^3", "description^2", "encoding"],
                        }
                    }
                ],
                "filter": [
                    {"term": {"object_type": object_type.value}}
                ],
            }
        }
    }

    result = await search(
        index=index,
        body=body,
        from_=(page - 1) * page_size,
        size=page_size,
    )

    hits = result.get("hits", {}).get("hits", [])
    total = result.get("hits", {}).get("total", {}).get("value", 0)
    documents = parse_es_hits(hits, "vertical")

    return {
        "final_documents": documents,
        "total": total,
    }
