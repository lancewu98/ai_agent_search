from ai_agent_search.agents.sub_agents.intent_recognition_agent import intent_recognition_agent
from ai_agent_search.core.models import QueryType
from ai_agent_search.main import build_initial_state


async def test_encoding_intent():
    state = build_initial_state(
        query="126325485758",
        user_id="test-user",
        session_id="test-session",
    )
    result = await intent_recognition_agent(state)
    assert result["query_type"] == QueryType.ENCODING
    assert result["intents"][0].slots["encoding"] == "126325485758"


async def test_vertical_search_intent():
    state = build_initial_state(
        query="采购订单",
        user_id="test-user",
        session_id="test-session",
    )
    result = await intent_recognition_agent(state)
    assert result["query_type"] == QueryType.VERTICAL_SEARCH


async def test_natural_language_intent():
    state = build_initial_state(
        query="查询A企业的采购和供应订单",
        user_id="test-user",
        session_id="test-session",
    )
    result = await intent_recognition_agent(state)
    assert result["query_type"] == QueryType.NATURAL_LANGUAGE
