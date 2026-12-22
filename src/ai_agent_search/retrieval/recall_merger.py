import asyncio
from collections import defaultdict

from ai_agent_search.config import settings
from ai_agent_search.core.models import RecallResult, SearchDocument, SearchObjectType
from ai_agent_search.retrieval.keyword_recall import keyword_recall
from ai_agent_search.retrieval.vector_recall import vector_recall


def _merge_recall_results(results: list[RecallResult]) -> RecallResult:
    """使用 RRF 融合关键词和向量召回，避免直接比较两种不同尺度的分数。"""
    documents: dict[str, SearchDocument] = {}
    fused_scores: dict[str, float] = defaultdict(float)
    for result in results:
        for rank, document in enumerate(result.documents, start=1):
            # 同一文档可能同时被关键词和向量召回，只在 source 里标记一次。
            if document.doc_id in documents:
                existing = documents[document.doc_id]
                if document.source not in existing.source.split("+"):
                    existing.source = f"{existing.source}+{document.source}"
            else:
                documents[document.doc_id] = document
            # RRF：每条路由按排名给 1/(60+rank) 的倒数分，融合后分数可跨路由比较。
            fused_scores[document.doc_id] += 1 / (60 + rank)

    merged_documents = sorted(
        documents.values(),
        key=lambda document: fused_scores[document.doc_id],
        reverse=True,
    )
    for document in merged_documents:
        document.score = fused_scores[document.doc_id]

    return RecallResult(
        source="hybrid_rrf",
        documents=merged_documents[: settings.search.top_k_recall],
        total_hits=sum(result.total_hits for result in results),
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
        # 两路召回互相独立，asyncio.gather 并行执行；return_exceptions 防止单路故障拖垮整体。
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
