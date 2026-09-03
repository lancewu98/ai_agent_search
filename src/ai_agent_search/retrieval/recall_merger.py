import asyncio

from ai_agent_search.config import settings
from ai_agent_search.core.models import RecallResult, SearchDocument, SearchObjectType
from ai_agent_search.retrieval.keyword_recall import keyword_recall
from ai_agent_search.retrieval.vector_recall import vector_recall


def _deduplicate_documents(documents: list[SearchDocument]) -> list[SearchDocument]:
    """按 doc_id 去重：重复文档取 max(score)，source 用 "+" 拼接标记多路命中。"""
    seen: dict[str, SearchDocument] = {}
    for doc in documents:
        if doc.doc_id not in seen:
            seen[doc.doc_id] = doc
        else:
            existing = seen[doc.doc_id]
            existing.score = max(existing.score, doc.score)
            existing.source = f"{existing.source}+{doc.source}"
    return list(seen.values())


def _merge_recall_results(results: list[RecallResult]) -> RecallResult:
    """合并多路召回结果：拼接 → 去重 → 按 score 降序 → 截取 top_k_recall。"""
    all_documents: list[SearchDocument] = []
    total_hits = 0

    for result in results:
        all_documents.extend(result.documents)
        total_hits += result.total_hits

    merged_documents = _deduplicate_documents(all_documents)
    merged_documents.sort(key=lambda d: d.score, reverse=True)

    return RecallResult(
        source="merged",
        documents=merged_documents[: settings.search.top_k_recall],
        total_hits=total_hits,
    )


async def parallel_recall(
    query: str,
    object_type: SearchObjectType | None = None,
    top_k: int | None = None,
) -> RecallResult:
    """
    并行召回入口：同时发起 keyword + vector 两路召回，合并去重后返回。
    可通过 enable_parallel_recall 配置降级为串行执行。
    """
    if settings.search.enable_parallel_recall:
        tasks = [
            keyword_recall(query, object_type, top_k),
            vector_recall(query, object_type, top_k),
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        valid_results = [r for r in results if isinstance(r, RecallResult)]
    else:
        kw_result = await keyword_recall(query, object_type, top_k)
        vec_result = await vector_recall(query, object_type, top_k)
        valid_results = [kw_result, vec_result]

    return _merge_recall_results(valid_results)
