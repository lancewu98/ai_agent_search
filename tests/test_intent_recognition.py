"""意图识别 Agent 单元测试：验证三类典型查询的路由分类是否正确。"""

from ai_agent_search.agents.sub_agents.intent_recognition_agent import intent_recognition_agent
from ai_agent_search.core.models import QueryType
from ai_agent_search.main import build_initial_state


async def test_encoding_intent():
    """纯数字编码查询应被识别为 ENCODING 类型，且编码槽位与输入一致。"""
    state = build_initial_state(
        query="126325485758",
        user_id="test-user",
        session_id="test-session",
    )
    result = await intent_recognition_agent(state)
    assert result["query_type"] == QueryType.ENCODING
    assert result["intents"][0].slots["encoding"] == "126325485758"


async def test_vertical_search_intent():
    """命中垂直业务关键词（采购订单）且无疑问词时应识别为 VERTICAL_SEARCH。"""
    state = build_initial_state(
        query="采购订单",
        user_id="test-user",
        session_id="test-session",
    )
    result = await intent_recognition_agent(state)
    assert result["query_type"] == QueryType.VERTICAL_SEARCH


async def test_natural_language_intent():
    """含自然语言疑问词（查询）时应识别为 NATURAL_LANGUAGE，即使同时命中垂直关键词。"""
    state = build_initial_state(
        query="查询A企业的采购和供应订单",
        user_id="test-user",
        session_id="test-session",
    )
    result = await intent_recognition_agent(state)
    assert result["query_type"] == QueryType.NATURAL_LANGUAGE
