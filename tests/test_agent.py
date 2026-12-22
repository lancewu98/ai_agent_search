import json

from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from ai_agent_search.agents import graph as graph_module
from ai_agent_search.agents.graph import (
    build_search_response,
    compile_agent,
    resume_agent_turn,
    run_agent_turn,
)
from ai_agent_search.config import settings
from ai_agent_search.core.models import SearchDocument
from ai_agent_search.tools import export_tools


class ScriptedModel:
    """按脚本返回响应，用来稳定测试 Agent 循环而无需调用真实大模型。"""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.bound_tools = []

    def bind_tools(self, tools):
        self.bound_tools = [tool.name for tool in tools]
        return self

    async def ainvoke(self, messages):
        self.calls.append(messages)
        response = self.responses.pop(0)
        return response(messages) if callable(response) else response


class EchoHistoryModel:
    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        return AIMessage(content=f"历史消息数={len(messages) - 1}")


class AlwaysToolModel:
    def __init__(self):
        self.calls = 0

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        self.calls += 1
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "lookup_order",
                    "args": {"order_id": "po-001"},
                    "id": f"call-{self.calls}",
                    "type": "tool_call",
                }
            ],
        )


@tool
async def lookup_order(order_id: str) -> str:
    """根据订单 ID 查询订单。"""
    return json.dumps(
        {
            "documents": [
                {
                    "doc_id": order_id,
                    "name": "采购订单202608241349",
                    "encoding": "126325483658",
                    "description": "A企业的钢铁基体采购订单",
                    "object_type": "purchase_order",
                    "metadata": {"enterprise": "A企业"},
                }
            ],
            "returned": 1,
            "matched_total": 1,
        },
        ensure_ascii=False,
    )


def _tool_call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": name,
                "args": args,
                "id": call_id,
                "type": "tool_call",
            }
        ],
    )


async def test_auth_failure_ends_before_agent_runs():
    async def deny_auth(state):
        return {"auth_passed": False}

    model = ScriptedModel([])
    graph = compile_agent(
        model=model,
        tools=[lookup_order],
        checkpointer=InMemorySaver(),
        auth_node=deny_auth,
    )

    output, _ = await run_agent_turn(graph, "查询采购订单", "u1", "s1")

    assert output.value["auth_passed"] is False
    assert model.calls == []


async def test_encoding_query_uses_fast_path_without_llm(monkeypatch):
    async def fake_query_order_by_encoding(encoding):
        return [
            SearchDocument(
                doc_id="po-002",
                name="采购订单202608241440",
                encoding=encoding,
                description="B企业的黄铜基体采购订单",
                object_type="purchase_order",
            )
        ]

    monkeypatch.setattr(graph_module, "query_order_by_encoding", fake_query_order_by_encoding)
    model = ScriptedModel([])
    graph = compile_agent(
        model=model,
        tools=[lookup_order],
        checkpointer=InMemorySaver(),
    )

    output, _ = await run_agent_turn(graph, "126325485758", "u1", "s-fast")
    response = build_search_response(output, "126325485758", "s-fast")

    assert model.calls == []
    assert response.execution_mode == "fast_path"
    assert response.documents[0].doc_id == "po-002"
    assert "126325485758" in response.answer


async def test_order_id_query_uses_fast_path_without_llm(monkeypatch):
    async def fake_query_order_by_id(order_id):
        return [
            SearchDocument(
                doc_id=order_id,
                name="采购订单202608241349",
                encoding="126325483658",
                description="A企业的钢铁基体采购订单",
                object_type="purchase_order",
            )
        ]

    monkeypatch.setattr(graph_module, "query_order_by_id", fake_query_order_by_id)
    model = ScriptedModel([])
    graph = compile_agent(
        model=model,
        tools=[lookup_order],
        checkpointer=InMemorySaver(),
    )

    output, _ = await run_agent_turn(graph, "po-001", "u1", "s-order-id")
    response = build_search_response(output, "po-001", "s-order-id")

    assert model.calls == []
    assert response.execution_mode == "fast_path"
    assert response.documents[0].doc_id == "po-001"
    assert "po-001" in response.answer


async def test_agent_loop_calls_tool_and_returns_documents():
    model = ScriptedModel(
        [
            _tool_call("lookup_order", {"order_id": "po-001"}, "call-1"),
            AIMessage(content="已找到采购订单 po-001。"),
        ]
    )
    graph = compile_agent(
        model=model,
        tools=[lookup_order],
        checkpointer=InMemorySaver(),
    )

    output, _ = await run_agent_turn(graph, "查询 po-001", "u1", "s1")
    response = build_search_response(output, "查询 po-001", "s1")

    assert response.status == "completed"
    assert response.answer == "已找到采购订单 po-001。"
    assert response.documents[0].doc_id == "po-001"
    assert response.tool_calls[0].tool_name == "lookup_order"
    assert len(model.calls) == 2


async def test_checkpointer_keeps_session_memory():
    graph = compile_agent(
        model=EchoHistoryModel(),
        tools=[lookup_order],
        checkpointer=InMemorySaver(),
    )

    first_output, _ = await run_agent_turn(graph, "我叫小明", "u1", "same-session")
    first = build_search_response(first_output, "我叫小明", "same-session")
    second_output, _ = await run_agent_turn(graph, "我叫什么？", "u1", "same-session")
    second = build_search_response(second_output, "我叫什么？", "same-session")
    other_output, _ = await run_agent_turn(graph, "新会话", "u1", "other-session")
    other = build_search_response(other_output, "新会话", "other-session")

    assert first.answer == "历史消息数=1"
    assert second.answer == "历史消息数=3"
    assert other.answer == "历史消息数=1"


async def test_agent_loop_stops_at_max_iterations(monkeypatch):
    monkeypatch.setattr(settings.agent, "max_iterations", 2)
    model = AlwaysToolModel()
    graph = compile_agent(
        model=model,
        tools=[lookup_order],
        checkpointer=InMemorySaver(),
    )

    output, _ = await run_agent_turn(graph, "不断查询", "u1", "s1")
    response = build_search_response(output, "不断查询", "s1")

    assert model.calls == 2
    assert "最大推理步数" in response.answer


async def test_export_tool_pauses_for_confirmation_and_writes_file(tmp_path, monkeypatch):
    monkeypatch.setattr(settings.export, "root_dir", str(tmp_path))

    async def fake_query_orders(query, object_type=None, enterprise=None, top_k=5):
        return (
            [
                SearchDocument(
                    doc_id="po-001",
                    name="采购订单202608241349",
                    encoding="126325483658",
                    description="A企业的钢铁基体采购订单",
                    object_type="purchase_order",
                    metadata={"enterprise": "A企业", "material": "钢铁基体"},
                )
            ],
            1,
        )

    monkeypatch.setattr(export_tools, "query_orders", fake_query_orders)
    model = ScriptedModel(
        [
            _tool_call(
                "export_orders",
                {
                    "query": "A企业的采购订单",
                    "enterprise": "A企业",
                },
                "call-export-1",
            ),
            AIMessage(content="已按确认导出 1 条订单。"),
        ]
    )
    graph = compile_agent(
        model=model,
        tools=export_tools.EXPORT_TOOLS,
        checkpointer=InMemorySaver(),
    )

    output, config = await run_agent_turn(graph, "导出A企业的采购订单", "u1", "s-export")
    waiting = build_search_response(output, "导出A企业的采购订单", "s-export")

    assert waiting.status == "waiting_user"
    assert waiting.human_prompt is not None
    assert waiting.human_prompt.tool_name == "export_orders"
    assert list(tmp_path.iterdir()) == []

    resumed_output = await resume_agent_turn(
        graph,
        config,
        confirmed=True,
        destination="reports/2026",
        comment="确认导出",
    )
    completed = build_search_response(resumed_output, "", "s-export")
    exported_files = list((tmp_path / "reports" / "2026").glob("*.csv"))

    assert completed.status == "completed"
    assert completed.answer == "已按确认导出 1 条订单。"
    assert len(exported_files) == 1
    assert "采购订单202608241349" in exported_files[0].read_text(encoding="utf-8-sig")
