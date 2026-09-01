from typing import Any

from ai_agent_search.config import settings
from ai_agent_search.core.models import RecallResult, SearchObjectType
from ai_agent_search.embeddings.embedding_service import encode_query
from ai_agent_search.retrieval import parse_es_hits
from ai_agent_search.retrieval.es_client import search


async def vector_recall(
    query: str,
    object_type: SearchObjectType | None = None,
    top_k: int | None = None,
) -> RecallResult:
    top_k = top_k or settings.search.top_k_recall
    index = f"{settings.elasticsearch.index_prefix}_*"

    query_vector = encode_query(query).tolist()

    filter_clauses: list[dict[str, Any]] = []
    if object_type and object_type != SearchObjectType.UNKNOWN:
        filter_clauses.append({"term": {"object_type": object_type.value}})

    knn_body: dict[str, Any] = {
        "field": "embedding",
        "query_vector": query_vector,
        "k": top_k,
        "num_candidates": top_k * 10,
    }
    if filter_clauses:
        knn_body["filter"] = {"bool": {"filter": filter_clauses}}

    body = {
        "knn": knn_body,
        "track_total_hits": True,
    }

    result = await search(index=index, body=body, size=top_k)
    hits = result.get("hits", {}).get("hits", [])
    total = result.get("hits", {}).get("total", {}).get("value", 0)

    return RecallResult(
        source="vector",
        documents=parse_es_hits(hits, "vector"),
        total_hits=total,
    )
