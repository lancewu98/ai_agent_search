import json
from typing import Literal

from langchain_core.tools import tool

from ai_agent_search.config import settings
from ai_agent_search.core.models import SearchDocument, SearchObjectType
from ai_agent_search.ranking.bm25_reranker import BM25Reranker
from ai_agent_search.retrieval import parse_es_hits
from ai_agent_search.retrieval.es_client import search
from ai_agent_search.retrieval.recall_merger import parallel_recall


def _serialize_documents(
    documents: list[SearchDocument],
    matched_total: int | None = None,
) -> str:
    """把订单列表序列化为稳定的 JSON 字符串，供工具消息和接口响应的文档提取使用。"""
    payload = {
        "documents": [document.model_dump(mode="json") for document in documents],
        "returned": len(documents),
        "matched_total": len(documents) if matched_total is None else matched_total,
    }
    return json.dumps(payload, ensure_ascii=False)


async def query_orders(
    query: str,
    object_type: str | None = None,
    enterprise: str | None = None,
    top_k: int = 5,
) -> tuple[list[SearchDocument], int]:
    """执行混合检索、可选企业过滤和本地 BM25 精排，供查询与导出工具复用。"""
    # 把工具参数转成领域枚举，再进行关键词 + 向量双路召回。
    order_type = SearchObjectType(object_type) if object_type else None
    recall_result = await parallel_recall(query=query, object_type=order_type)
    documents = recall_result.documents

    # enterprise 过滤放在召回之后，学习项目里用内存过滤简化；生产环境更推荐带 ES filter。
    if enterprise:
        expected = enterprise.lower()
        documents = [
            document
            for document in documents
            if expected in str(document.metadata.get("enterprise", "")).lower()
            or expected in document.name.lower()
            or expected in document.description.lower()
        ]

    # 候选超过 top_k 时，用 jieba + BM25 在较小候选集上做第二遍精排。
    limit = max(1, min(top_k, settings.search.top_k_rerank))
    if len(documents) > limit:
        reranker = BM25Reranker(
            [{"text": f"{document.name} {document.description}"} for document in documents]
        )
        ranked = reranker.rerank(query, top_k=limit)
        documents = [documents[index] for index, _ in ranked if index < len(documents)]
    else:
        documents = documents[:limit]

    return documents, recall_result.total_hits


@tool
async def search_orders(
    query: str,
    object_type: Literal["purchase_order", "supply_order"] | None = None,
    enterprise: str | None = None,
    top_k: int = 5,
) -> str:
    """
    使用关键词和向量混合检索采购/供应订单。

    query 用于描述订单名称、材料、编码或自然语言条件；object_type 可选
    purchase_order 或 supply_order；enterprise 可按企业名称过滤。
    """
    documents, matched_total = await query_orders(
        query=query,
        object_type=object_type,
        enterprise=enterprise,
        top_k=top_k,
    )
    return _serialize_documents(documents, matched_total=matched_total)


async def query_order_by_encoding(encoding: str) -> list[SearchDocument]:
    """
    按 6~20 位编码直接查询 Elasticsearch。

    这是确定性快速路径的底层函数：不需要模型判断，供编码精确查询和
    LangChain 工具共同复用。
    """
    encoding = encoding.strip()
    if not encoding.isdigit() or not 6 <= len(encoding) <= 20:
        return []

    body = {"query": {"term": {"encoding": encoding}}}
    result = await search(
        index=f"{settings.elasticsearch.index_prefix}_*",
        body=body,
        size=1,
    )
    hits = result.get("hits", {}).get("hits", [])
    return parse_es_hits(hits, "encoding_exact")


async def query_order_by_id(order_id: str) -> list[SearchDocument]:
    """按订单 ID 直接查询详情，供确定性快速路径和工具共同复用。"""
    order_id = order_id.strip()
    if not order_id:
        return []

    body = {"query": {"ids": {"values": [order_id]}}}
    result = await search(
        index=f"{settings.elasticsearch.index_prefix}_*",
        body=body,
        size=1,
    )
    hits = result.get("hits", {}).get("hits", [])
    return parse_es_hits(hits, "order_detail")


@tool
async def lookup_order_by_encoding(encoding: str) -> str:
    """按 6~20 位订单编码进行精确查询，例如 126325485758。"""
    encoding = encoding.strip()
    if not encoding.isdigit() or not 6 <= len(encoding) <= 20:
        return json.dumps(
            {"documents": [], "error": "订单编码应为 6~20 位纯数字"},
            ensure_ascii=False,
        )
    documents = await query_order_by_encoding(encoding)
    return _serialize_documents(documents)


@tool
async def get_order_detail(order_id: str) -> str:
    """根据订单 ID 查询完整详情，例如 po-001 或 so-001。"""
    order_id = order_id.strip()
    if not order_id:
        return json.dumps({"documents": [], "error": "订单 ID 不能为空"}, ensure_ascii=False)

    documents = await query_order_by_id(order_id)
    if not documents:
        return json.dumps(
            {"documents": [], "error": f"未找到订单 {order_id}"},
            ensure_ascii=False,
        )
    return _serialize_documents(documents)


ORDER_TOOLS = [search_orders, lookup_order_by_encoding, get_order_detail]
