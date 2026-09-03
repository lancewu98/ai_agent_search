from typing import Any

from ai_agent_search.config import settings
from ai_agent_search.core.models import SearchObjectType

# NL2DSL 系统提示词：指导 LLM 将自然语言转为 ES DSL 查询体
_NL2DSL_SYSTEM_PROMPT = """你是一个搜索查询语义解析引擎。将用户的自然语言查询转换为 Elasticsearch DSL 查询体。

支持的搜索对象类型：
- purchase_order: 采购订单
- supply_order: 供应订单

支持的搜索字段：
- name: 名称
- encoding: 编码（精确匹配）
- description: 描述
- object_type: 搜索对象类型
- enterprise: 企业名称
- material: 材料类型

返回格式要求（JSON）：
{
  "dsl": { "query": { ... } },
  "object_types": [...],
  "intent_summary": "意图描述"
}

规则：
1. 关键词模糊匹配使用 match 或 match_phrase
2. 编码精确匹配使用 term
3. 多条件使用 bool + must/should/filter
4. 如果无法解析，返回空的 dsl
"""


def _parse_object_type_from_query(query: str) -> list[SearchObjectType]:
    """从查询文本中提取对象类型（LLM 失败时的 fallback 方案）。"""
    types: list[SearchObjectType] = []
    if "采购" in query:
        types.append(SearchObjectType.PURCHASE_ORDER)
    if "供应" in query:
        types.append(SearchObjectType.SUPPLY_ORDER)
    return types


def build_encoding_dsl(encoding: str) -> dict[str, Any]:
    """构建编码精确匹配的 ES DSL。"""
    return {
        "query": {
            "term": {"encoding": encoding}
        }
    }


def build_keyword_dsl(
    query: str,
    object_types: list[SearchObjectType] | None = None,
) -> dict[str, Any]:
    """构建关键词 multi_match + 可选对象类型过滤的 ES DSL。"""
    must_clauses: list[dict[str, Any]] = [
        {
            "multi_match": {
                "query": query,
                "fields": ["name^3", "description^2", "enterprise", "material"],
                "type": "best_fields",
            }
        }
    ]

    if object_types:
        filter_clauses = [
            {"terms": {"object_type": [t.value for t in object_types]}}
        ]
    else:
        filter_clauses = []

    dsl: dict[str, Any] = {"bool": {"must": must_clauses}}
    if filter_clauses:
        dsl["bool"]["filter"] = filter_clauses

    return {"query": dsl}


async def nl_to_dsl(query: str) -> dict[str, Any] | None:
    """
    自然语言 → ES DSL 转换（LLM 调用）。
    使用 JSON 输出格式约束模型返回，失败时自动 fallback 到本地关键词 DSL。
    """
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=settings.llm.model,
        api_key=settings.llm.api_key,
        base_url=settings.llm.base_url,
        temperature=0,
        model_kwargs={"response_format": {"type": "json_object"}},
    )

    messages = [
        {"role": "system", "content": _NL2DSL_SYSTEM_PROMPT},
        {"role": "user", "content": f"查询：{query}"},
    ]

    response = await llm.ainvoke(messages)

    try:
        import json
        result = json.loads(response.content)
        return result
    except Exception:
        # LLM 返回格式异常或解析失败 → 降级到本地关键词 DSL
        object_types = _parse_object_type_from_query(query)
        return {
            "dsl": build_keyword_dsl(query, object_types),
            "object_types": [t.value for t in object_types],
            "intent_summary": f"关键词搜索: {query}",
        }
