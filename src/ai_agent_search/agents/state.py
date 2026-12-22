from typing import Annotated, Literal

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from ai_agent_search.core.models import SearchDocument


class AgentState(TypedDict, total=False):
    """LangGraph Agent 的共享状态，messages 会按会话线程持久化。"""
    query: str
    user_id: str
    session_id: str
    auth_passed: bool
    iterations: int
    # execution_mode 标识本轮走确定性快速路径还是 LLM Agent。
    execution_mode: Literal["agent", "fast_path"]
    # 确定性查询不经过 ToolMessage，直接用该字段把文档返回给 API。
    direct_documents: list[SearchDocument]
    messages: Annotated[list[AnyMessage], add_messages]
