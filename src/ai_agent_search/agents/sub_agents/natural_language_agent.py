from typing import Any

from ai_agent_search.agents.state import SearchState
from ai_agent_search.config import settings
from ai_agent_search.ranking.bm25_reranker import BM25Reranker
from ai_agent_search.retrieval import parse_es_hits
from ai_agent_search.retrieval.es_client import search
from ai_agent_search.retrieval.nl2dsl import nl_to_dsl


async def natural_language_agent(state: SearchState) -> dict:
    query = state["query"]
    object_types = state.get("object_types", [])

    nlp_result = await nl_to_dsl(query)
    dsl = (nlp_result or {}).get("dsl")

    if not dsl:
        dsl = {
            "query": {
                "multi_match": {
                    "query": query,
                    "fields": ["name^3", "description^2", "encoding"],
                }
            }
        }

    filter_clauses: list[dict[str, Any]] = []
    if object_types:
        filter_clauses.append(
            {"terms": {"object_type": [t.value for t in object_types]}}
        )

    if filter_clauses:
        dsl = {
            "query": {
                "bool": {
                    "must": [dsl["query"]],
                    "filter": filter_clauses,
                }
            }
        }

    index = f"{settings.elasticsearch.index_prefix}_*"
    result = await search(index=index, body=dsl, size=settings.search.top_k_recall)

    hits = result.get("hits", {}).get("hits", [])
    total = result.get("hits", {}).get("total", {}).get("value", 0)
    documents = parse_es_hits(hits, "nlp_dsl")

    top_k = settings.search.top_k_rerank
    if len(documents) > top_k:
        rerank_docs = [
            {"text": f"{doc.name} {doc.description}"} for doc in documents
        ]
        reranker = BM25Reranker(rerank_docs)
        ranked_indices = reranker.rerank(query, top_k=top_k)
        final_documents = [
            documents[idx] for idx, _ in ranked_indices if idx < len(documents)
        ]
    else:
        final_documents = documents[:top_k]

    return {
        "candidate_documents": documents,
        "final_documents": final_documents,
        "total": total,
    }
