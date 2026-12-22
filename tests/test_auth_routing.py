"""鉴权短路路由测试：验证鉴权失败时不会进入意图识别。"""

from ai_agent_search.agents import graph as graph_module
from ai_agent_search.agents.coordinator import route_after_auth
from ai_agent_search.main import build_initial_state


def test_route_after_auth_allows_passed_auth():
    """鉴权通过时应进入意图识别节点。"""
    assert route_after_auth({"auth_passed": True}) == "intent_recognition"


def test_route_after_auth_ends_failed_auth():
    """鉴权失败时应直接结束工作流。"""
    assert route_after_auth({"auth_passed": False}) == "end"


async def test_failed_auth_short_circuits_before_intent(monkeypatch):
    """鉴权失败时，工作流不应执行意图识别节点。"""
    intent_called = False

    async def fake_auth(state):
        return {"auth_passed": False}

    async def fake_intent(state):
        nonlocal intent_called
        intent_called = True
        return {}

    monkeypatch.setattr(graph_module, "auth_agent", fake_auth)
    monkeypatch.setattr(graph_module, "intent_recognition_agent", fake_intent)

    workflow = graph_module.compile_workflow()
    initial_state = build_initial_state(
        query="采购订单",
        user_id="test-user",
        session_id="test-session",
    )

    result = await workflow.ainvoke(initial_state)

    assert result["auth_passed"] is False
    assert intent_called is False
