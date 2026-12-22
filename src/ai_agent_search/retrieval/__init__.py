from typing import Any

from ai_agent_search.core.models import SearchDocument, SearchObjectType


def parse_es_hits(hits: list[dict[str, Any]], source: str) -> list[SearchDocument]:
    """将 ES 返回的 hits 数组统一转换为 SearchDocument 列表。"""
    documents = []
    for hit in hits:
        src = hit["_source"]
        documents.append(
            SearchDocument(
                doc_id=hit["_id"],
                name=src.get("name", ""),
                encoding=src.get("encoding", ""),
                description=src.get("description", ""),
                object_type=SearchObjectType(src.get("object_type", "unknown")),
                score=hit.get("_score", 0.0) or 0.0,
                source=source,
                metadata={k: v for k, v in src.items() if k != "embedding"},
            )
        )
    return documents
