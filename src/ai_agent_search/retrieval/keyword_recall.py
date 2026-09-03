from typing import Any

from ai_agent_search.config import settings
from ai_agent_search.core.models import RecallResult, SearchObjectType
from ai_agent_search.retrieval import parse_es_hits
from ai_agent_search.retrieval.es_client import search


async def keyword_recall(
    query: str,
    object_type: SearchObjectType | None = None,
    top_k: int | None = None,
) -> RecallResult:
    """
    关键词倒排召回：使用 ES multi_match 在 name/description/encoding 字段做 BM25 检索。
    可附加 object_type term 过滤条件。
    """
    top_k = top_k or settings.search.top_k_recall
    index = f"{settings.elasticsearch.index_prefix}_*"

    must_clauses: list[dict[str, Any]] = [
        {
            "multi_match": {
                "query": query,
                "fields": ["name^3", "description^2", "encoding"],
                "type": "best_fields",
                "operator": "or",
            }
        }
    ]

    if object_type and object_type != SearchObjectType.UNKNOWN:
        must_clauses.append({"term": {"object_type": object_type.value}})

    body = {
        "query": {
            "bool": {
                "must": must_clauses,
            }
        },
        "track_total_hits": True,
    }

    result = await search(index=index, body=body, size=top_k)
    hits = result.get("hits", {}).get("hits", [])
    total = result.get("hits", {}).get("total", {}).get("value", 0)

    return RecallResult(
        source="keyword",
        documents=parse_es_hits(hits, "keyword"),
        total_hits=total,
    )
