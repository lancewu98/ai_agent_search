from typing import Any

from ai_agent_search.agents.state import SearchState
from ai_agent_search.config import settings
from ai_agent_search.retrieval import parse_es_hits
from ai_agent_search.retrieval.es_client import search


async def encoding_search_agent(state: SearchState) -> dict:
    intents = state["intents"]
    if not intents:
        return {"error": "no_intent"}

    encoding = intents[0].slots.get("encoding", "")
    index = f"{settings.elasticsearch.index_prefix}_*"

    body: dict[str, Any] = {
        "query": {
            "term": {"encoding": encoding}
        }
    }

    result = await search(index=index, body=body, size=1)
    hits = result.get("hits", {}).get("hits", [])

    if not hits:
        return {
            "final_documents": [],
            "total": 0,
            "encoding_match": None,
        }

    documents = parse_es_hits(hits, "encoding_exact")
    doc = documents[0]
    doc.score = 1.0

    return {
        "final_documents": [doc],
        "total": 1,
        "encoding_match": doc.object_type,
    }
