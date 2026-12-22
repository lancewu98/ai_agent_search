from typing import Annotated

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict, total=False):
    """LangGraph Agent 的共享状态，messages 会按会话线程持久化。"""
    query: str
    user_id: str
    session_id: str
    auth_passed: bool
    iterations: int
    messages: Annotated[list[AnyMessage], add_messages]
