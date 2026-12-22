import json
import logging
import re
from typing import Any

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command

from ai_agent_search.agents.state import AgentState
from ai_agent_search.config import settings
from ai_agent_search.core.models import (
    HumanPrompt,
    SearchDocument,
    SearchResponse,
    ToolTrace,
)
from ai_agent_search.tools import build_tools
from ai_agent_search.tools.order_tools import query_order_by_encoding, query_order_by_id

logger = logging.getLogger(__name__)

_ENCODING_QUERY_PATTERN = re.compile(r"^\d{6,20}$")
_ORDER_ID_QUERY_PATTERN = re.compile(r"^(?:po|so)-\d+$", re.IGNORECASE)

AGENT_SYSTEM_PROMPT = """你是企业只读订单智能助手，负责查询采购订单、供应订单以及相关审批和供应商信息。

工具使用规则：
1. 订单事实必须来自工具结果，不得凭空编造订单、编码、企业或审批状态。
2. 纯编码和纯订单 ID 查询会由系统提前走确定性快速路径；复杂问题中包含编码时仍可调用 lookup_order_by_encoding。
3. 自然语言或条件查询调用 search_orders；已知订单 ID 时可用 get_order_detail。
4. 如果工具列表中存在 erp_ 开头的 MCP 工具，用它们查询供应商状态或订单审批状态。
5. 项目只允许查询和导出，不能修改、取消或创建业务订单。
6. 用户需要导出查询结果时调用 export_orders；该工具会暂停并询问用户是否导出以及导出目录，只有用户确认后才生成文件。
7. 如果用户只是查询而没有要求导出，可以在最终回答后简短询问是否需要导出，但不要自行调用 export_orders。
8. 工具没有结果时先说明未找到，可以调整关键词再尝试一次，不要反复调用相同参数。
9. 最终回答简洁明确，列出命中订单的名称、编码、类型和关键描述。
"""


async def auth_agent(state: AgentState) -> dict:
    """鉴权节点：学习项目中为占位实现，生产环境可接入 SSO、JWT 或权限中心。"""
    return {"auth_passed": True}


def detect_fast_path(query: str) -> str | None:
    """
    判断查询是否可以绕过 LLM 直接执行。

    当前只处理两类完全确定、无需语义推理的输入：
    - 6~20 位纯数字：订单编码精确查询；
    - po-001 / so-001 这类纯订单 ID：订单详情查询。

    返回 "encoding"、"order_id" 或 None。
    """
    normalized = query.strip()
    if _ENCODING_QUERY_PATTERN.fullmatch(normalized):
        return "encoding"
    if _ORDER_ID_QUERY_PATTERN.fullmatch(normalized):
        return "order_id"
    return None


def route_after_auth(state: AgentState) -> str:
    """鉴权后分流：失败结束；确定性查询走快速路径；复杂查询进入 LLM Agent。"""
    if not state.get("auth_passed", False):
        return "end"
    if detect_fast_path(state.get("query", "")):
        return "fast_path"
    return "agent"


def _format_fast_path_answer(documents: list[SearchDocument], description: str) -> str:
    """确定性查询的固定格式回答，避免为了拼接已知结果调用大模型。"""
    if not documents:
        return f"未找到{description}对应的订单。"
    lines = ["已通过精确查询找到以下订单："]
    for document in documents:
        lines.append(
            f"- {document.name}（订单 ID：{document.doc_id}，编码：{document.encoding}，"
            f"类型：{document.object_type.value}）：{document.description}"
        )
    return "\n".join(lines)


async def fast_path_node(state: AgentState) -> dict:
    """
    不调用大模型的确定性查询节点。

    该节点直接调用 Elasticsearch 查询函数，并把结果写入消息和
    direct_documents，后续 API 可以直接返回结构化文档。
    """
    query = state.get("query", "").strip()
    route = detect_fast_path(query)

    try:
        if route == "encoding":
            documents = await query_order_by_encoding(query)
            description = f"编码 {query}"
        elif route == "order_id":
            documents = await query_order_by_id(query.lower())
            description = f"订单 ID {query}"
        else:
            documents = []
            description = f"查询 {query}"
    except Exception:
        logger.exception("Fast path query failed")
        return {
            "messages": [AIMessage(content="订单查询服务暂时不可用，请稍后重试。")],
            "execution_mode": "fast_path",
            "direct_documents": [],
        }

    answer = _format_fast_path_answer(documents, description)
    return {
        "messages": [AIMessage(content=answer)],
        "execution_mode": "fast_path",
        "direct_documents": documents,
    }


def create_chat_model() -> ChatOpenAI:
    """创建 OpenAI 兼容的聊天模型实例。"""
    return ChatOpenAI(
        model=settings.llm.model,
        api_key=settings.llm.api_key or "not-configured",
        base_url=settings.llm.base_url or None,
        temperature=settings.llm.temperature,
        max_tokens=settings.llm.max_tokens,
    )


def create_agent_node(model: Any):
    """创建调用大模型的 Agent 节点；模型响应对应下一步工具调用或最终回答。"""

    async def agent_node(state: AgentState) -> dict:
        iterations = state.get("iterations", 0)
        if iterations >= settings.agent.max_iterations:
            return {
                "messages": [
                    AIMessage(
                        content="已达到最大推理步数，已停止继续调用工具。请缩小查询范围后重试。"
                    )
                ]
            }

        history = state.get("messages", [])[-settings.agent.max_history_messages :]
        prompt_messages = [SystemMessage(content=AGENT_SYSTEM_PROMPT), *history]

        try:
            response = await model.ainvoke(prompt_messages)
        except Exception:
            logger.exception("LLM call failed")
            response = AIMessage(content="模型服务暂时不可用，请稍后重试。")

        return {
            "messages": [response],
            "iterations": iterations + 1,
        }

    return agent_node


def route_after_agent(state: AgentState) -> str:
    """模型发出工具调用则进入工具节点，否则输出最终回答并结束。"""
    messages = state.get("messages", [])
    if messages and isinstance(messages[-1], AIMessage) and messages[-1].tool_calls:
        return "tools"
    return "end"


def compile_agent(
    model: Any | None = None,
    tools: list[BaseTool] | None = None,
    checkpointer: Any | None = None,
    auth_node: Any | None = None,
):
    """编译带有鉴权、只读工具循环、导出确认和会话记忆的 Agent 图。"""
    # 模型可以注入假模型用于测试；工具和 Checkpointer 也会在 FastAPI 启动时组装。
    model = model if model is not None else create_chat_model()
    tools = list(tools) if tools is not None else build_tools()
    checkpointer = checkpointer if checkpointer is not None else InMemorySaver()
    auth_node = auth_node if auth_node is not None else auth_agent

    # bind_tools 把工具 Schema 告诉模型，模型才能输出 tool_calls。
    bound_model = model.bind_tools(tools)

    workflow = StateGraph(AgentState)
    workflow.add_node("auth", auth_node)
    workflow.add_node("fast_path", fast_path_node)
    workflow.add_node("agent", create_agent_node(bound_model))
    workflow.add_node("tools", ToolNode(tools, handle_tool_errors=True))

    workflow.add_edge(START, "auth")
    # 鉴权条件边：失败直接 END，通过才进入 Agent 节点。
    workflow.add_conditional_edges(
        "auth",
        route_after_auth,
        {
            "fast_path": "fast_path",
            "agent": "agent",
            "end": END,
        },
    )
    workflow.add_edge("fast_path", END)
    # Agent 条件边：有 tool_calls 就进入工具节点，否则结束。
    workflow.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "tools": "tools",
            "end": END,
        },
    )
    # 工具执行完成后回到 Agent，让模型观察结果并决定继续或回答。
    workflow.add_edge("tools", "agent")
    return workflow.compile(checkpointer=checkpointer)


def make_thread_config(user_id: str, session_id: str) -> dict[str, Any]:
    """根据用户和会话生成持久化线程 ID。"""
    return {"configurable": {"thread_id": f"{user_id}:{session_id}"}}


def build_initial_state(query: str, user_id: str, session_id: str) -> AgentState:
    """构造一轮新对话的初始状态，messages 会由 Checkpointer 自动追加。"""
    return {
        "query": query,
        "user_id": user_id,
        "session_id": session_id,
        "auth_passed": False,
        "iterations": 0,
        "execution_mode": "agent",
        "direct_documents": [],
        "messages": [HumanMessage(content=query)],
    }


async def run_agent_turn(
    graph: Any,
    query: str,
    user_id: str,
    session_id: str,
) -> tuple[Any, dict[str, Any]]:
    """执行一轮用户查询，返回 LangGraph 输出和可用于恢复的配置。"""
    # thread_id 是 Checkpointer 定位会话的关键，同一会话多次请求会共享历史。
    config = make_thread_config(user_id, session_id)
    output = await graph.ainvoke(
        build_initial_state(query, user_id, session_id),
        config=config,
        version="v2",
    )
    return output, config


async def resume_agent_turn(
    graph: Any,
    config: dict[str, Any],
    confirmed: bool,
    destination: str = "",
    comment: str = "",
) -> Any:
    """提交用户对导出和目录的确认结果，从 interrupt 暂停处恢复 Agent。"""
    return await graph.ainvoke(
        Command(
            resume={
                "confirmed": confirmed,
                "destination": destination,
                "comment": comment,
            }
        ),
        config=config,
        version="v2",
    )


def _current_turn_messages(messages: list[AnyMessage]) -> list[AnyMessage]:
    """只返回最后一个用户消息之后的当前轮消息，避免历史文档污染本次响应。"""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return messages[index + 1 :]
    return messages


def _extract_documents(messages: list[AnyMessage]) -> list[SearchDocument]:
    documents: dict[str, SearchDocument] = {}
    for message in messages:
        if not isinstance(message, ToolMessage) or not isinstance(message.content, str):
            continue
        try:
            payload = json.loads(message.content)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("documents"), list):
            continue
        for item in payload["documents"]:
            try:
                document = SearchDocument.model_validate(item)
            except Exception:
                continue
            documents[document.doc_id] = document
    return list(documents.values())


def _extract_tool_traces(messages: list[AnyMessage]) -> list[ToolTrace]:
    tool_results = {
        message.tool_call_id: message
        for message in messages
        if isinstance(message, ToolMessage)
    }
    traces: list[ToolTrace] = []
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for tool_call in message.tool_calls:
            result_message = tool_results.get(tool_call.get("id", ""))
            preview = ""
            if result_message is not None:
                preview = str(result_message.content)[:300]
            traces.append(
                ToolTrace(
                    tool_name=tool_call["name"],
                    arguments=tool_call.get("args", {}),
                    result_preview=preview,
                )
            )
    return traces


def _extract_answer(messages: list[AnyMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage) and message.content:
            return message.content if isinstance(message.content, str) else str(message.content)
    return ""


def build_search_response(
    output: Any,
    query: str,
    session_id: str,
) -> SearchResponse:
    """把 GraphOutput 转换成 API 和 CLI 共用的响应对象。"""
    # 使用 version="v2" 时，输出是带 .value 和 .interrupts 的 GraphOutput。
    state = output.value if hasattr(output, "value") else output
    interrupts = getattr(output, "interrupts", ())
    messages = state.get("messages", [])
    current_messages = _current_turn_messages(messages)

    human_prompt = None
    if interrupts:
        # 导出工具中的 interrupt() 会把 payload 暴露到 interrupts 里。
        payload = interrupts[0].value if hasattr(interrupts[0], "value") else interrupts[0]
        if isinstance(payload, dict):
            human_prompt = HumanPrompt(
                tool_name=payload.get("tool_name", "unknown"),
                arguments=payload.get("arguments", {}),
                message=payload.get("message", ""),
            )

    documents = list(state.get("direct_documents", []))
    seen_ids = {document.doc_id for document in documents}
    for document in _extract_documents(current_messages):
        if document.doc_id not in seen_ids:
            documents.append(document)
            seen_ids.add(document.doc_id)

    resolved_query = query or state.get("query", "")
    return SearchResponse(
        query=resolved_query,
        session_id=session_id,
        execution_mode=state.get("execution_mode", "agent"),
        status="waiting_user" if interrupts else "completed",
        answer="" if interrupts else _extract_answer(current_messages),
        documents=documents,
        total=len(documents),
        tool_calls=_extract_tool_traces(current_messages),
        human_prompt=human_prompt,
    )
