from ai_agent_search.agents.state import SearchState
from ai_agent_search.core.models import QueryType
from ai_agent_search.rag.rag_generator import generate_rag_answer


async def rag_answer_generator(state: SearchState) -> dict:
    query = state["query"]
    documents = state.get("final_documents", [])

    if not documents:
        return {
            "answer": f"未找到与查询【{query}】相关的结果。",
        }

    answer = await generate_rag_answer(query, documents)
    return {"answer": answer}


def dispatch_by_query_type(state: SearchState) -> str:
    query_type = state.get("query_type", QueryType.KEYWORD_FALLBACK)

    if not state.get("auth_passed", False):
        return "end"

    mapping = {
        QueryType.ENCODING: "encoding_search",
        QueryType.VERTICAL_SEARCH: "vertical_search",
        QueryType.NATURAL_LANGUAGE: "natural_language_search",
        QueryType.KEYWORD_FALLBACK: "keyword_fallback",
    }

    return mapping.get(query_type, "keyword_fallback")
