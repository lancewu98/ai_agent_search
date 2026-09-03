import asyncio

from ai_agent_search.agents.state import SearchState
from ai_agent_search.config import settings
from ai_agent_search.core.models import SearchDocument
from ai_agent_search.ranking.bm25_reranker import BM25Reranker
from ai_agent_search.retrieval.recall_merger import parallel_recall


async def keyword_fallback_agent(state: SearchState) -> dict:
    """
    关键词兜底节点（能力最强的兜底方案）：
    1. 对每种对象类型并发执行 parallel_recall（关键词 + 向量双路召回）
    2. 合并所有召回结果并去重
    3. 候选超过 top_k_rerank 时用 BM25 精排，否则直接截取
    """
    query = state["query"]
    object_types = state.get("object_types", [])

    # 按对象类型并发发起召回，无类型时发起一路通用召回
    if object_types:
        recall_tasks = [
            parallel_recall(query, obj_type) for obj_type in object_types
        ]
    else:
        recall_tasks = [parallel_recall(query, None)]

    recall_results = await asyncio.gather(*recall_tasks, return_exceptions=True)

    # 收集所有有效召回的文档
    all_documents: list[SearchDocument] = []
    for res in recall_results:
        if hasattr(res, "documents"):
            all_documents.extend(res.documents)

    # 按 doc_id 去重
    seen_ids: set[str] = set()
    unique_documents: list[SearchDocument] = []
    for doc in all_documents:
        if doc.doc_id not in seen_ids:
            seen_ids.add(doc.doc_id)
            unique_documents.append(doc)

    # 精排：候选超阈值时用 BM25 重排，否则直接截取
    top_k = settings.search.top_k_rerank
    if len(unique_documents) > top_k:
        rerank_docs = [
            {"text": f"{doc.name} {doc.description}"} for doc in unique_documents
        ]
        reranker = BM25Reranker(rerank_docs)
        ranked_indices = reranker.rerank(query, top_k=top_k)
        # 用重排后的 BM25 分数替换原始分数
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
