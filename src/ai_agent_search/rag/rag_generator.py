from ai_agent_search.config import settings
from ai_agent_search.core.models import SearchDocument

# RAG 系统提示词：约束 LLM 只基于检索文档回答
_RAG_SYSTEM_PROMPT = """你是一个企业智能搜索助手。根据用户的搜索查询和检索到的相关文档，提供准确、简洁的回答。

回答规则：
1. 优先基于检索到的文档内容回答
2. 如果文档中有明确匹配的结果，列出关键信息
3. 如果没有匹配结果，说明未找到相关内容
4. 保持回答简洁，突出关键信息（名称、编码、描述）
"""


def _format_documents_for_context(documents: list[SearchDocument]) -> str:
    """将检索文档列表格式化为编号文本块，作为 LLM 上下文输入。"""
    if not documents:
        return "没有找到相关文档。"

    lines = []
    for i, doc in enumerate(documents, 1):
        lines.append(
            f"[{i}] 名称：{doc.name}\n"
            f"    编码：{doc.encoding}\n"
            f"    类型：{doc.object_type.value}\n"
            f"    描述：{doc.description}"
        )
    return "\n\n".join(lines)


async def generate_rag_answer(
    query: str,
    documents: list[SearchDocument],
) -> str:
    """基于检索文档调用 LLM 生成自然语言回答（RAG 生成阶段）。"""
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=settings.llm.model,
        api_key=settings.llm.api_key,
        base_url=settings.llm.base_url,
        temperature=settings.llm.temperature,
        max_tokens=settings.llm.max_tokens,
    )

    context = _format_documents_for_context(documents)

    messages = [
        {"role": "system", "content": _RAG_SYSTEM_PROMPT},
        {"role": "user", "content": f"查询：{query}\n\n检索到的相关文档：\n{context}"},
    ]

    response = await llm.ainvoke(messages)
    return response.content or ""
