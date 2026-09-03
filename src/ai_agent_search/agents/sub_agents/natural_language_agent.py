from typing import Any

from ai_agent_search.agents.state import SearchState
from ai_agent_search.config import settings
from ai_agent_search.ranking.bm25_reranker import BM25Reranker
from ai_agent_search.retrieval import parse_es_hits
from ai_agent_search.retrieval.es_client import search
from ai_agent_search.retrieval.nl2dsl import nl_to_dsl


async def natural_language_agent(state: SearchState) -> dict:
    """
    自然语言搜索节点：
    1. 首选调用 LLM 将自然语言转为 ES DSL
    2. LLM 失败时 fallback 到本地 multi_match 查询
    3. 候选文档超过 top_k_rerank 时，用本地 BM25 重排精选
    """
    query = state["query"]
    object_types = state.get("object_types", [])

    # 尝试 LLM 生成 DSL
    nlp_result = await nl_to_dsl(query)
    dsl = (nlp_result or {}).get("dsl")

    # LLM 失败 → fallback 到基础 multi_match
    if not dsl:
        dsl = {
            "query": {
                "multi_match": {
                    "query": query,
                    "fields": ["name^3", "description^2", "encoding"],
                }
            }
        }

    # 如果有对象类型过滤条件，包装为 bool 查询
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

    # 候选超过 top_k_rerank 时，用本地 BM25 精排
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
