import asyncio
from typing import Any

from ai_agent_search.agents.state import SearchState
from ai_agent_search.config import settings
from ai_agent_search.core.models import SearchDocument, SearchObjectType
from ai_agent_search.ranking.bm25_reranker import BM25Reranker
from ai_agent_search.retrieval.recall_merger import parallel_recall


async def keyword_fallback_agent(state: SearchState) -> dict:
    query = state["query"]
    object_types = state.get("object_types", [])

    if object_types:
        recall_tasks = [
            parallel_recall(query, obj_type) for obj_type in object_types
        ]
    else:
        recall_tasks = [parallel_recall(query, None)]

    recall_results = await asyncio.gather(*recall_tasks, return_exceptions=True)

    all_documents: list[SearchDocument] = []
    for res in recall_results:
        if hasattr(res, "documents"):
            all_documents.extend(res.documents)

    seen_ids: set[str] = set()
    unique_documents: list[SearchDocument] = []
    for doc in all_documents:
        if doc.doc_id not in seen_ids:
            seen_ids.add(doc.doc_id)
            unique_documents.append(doc)

    top_k = settings.search.top_k_rerank
    if len(unique_documents) > top_k:
        rerank_docs = [
            {"text": f"{doc.name} {doc.description}"} for doc in unique_documents
        ]
        reranker = BM25Reranker(rerank_docs)
        ranked_indices = reranker.rerank(query, top_k=top_k)
        reranked = [
            unique_documents[idx] | {"score": score}  # type: ignore[operator]
            for idx, score in ranked_indices
            if idx < len(unique_documents)
        ]
        final_documents = [
            SearchDocument(**doc) if isinstance(doc, dict) else doc
            for doc in reranked
        ]
    else:
        final_documents = unique_documents[:top_k]

    return {
        "candidate_documents": unique_documents,
        "final_documents": final_documents,
        "total": len(final_documents),
    }
