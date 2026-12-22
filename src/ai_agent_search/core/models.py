from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class SearchObjectType(str, Enum):
    """业务搜索对象类型。"""
    PURCHASE_ORDER = "purchase_order"
    SUPPLY_ORDER = "supply_order"
    UNKNOWN = "unknown"


class SearchDocument(BaseModel):
    """搜索命中的单条订单文档。"""
    doc_id: str
    name: str
    encoding: str
    description: str
    object_type: SearchObjectType
    score: float = 0.0
    source: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class RecallResult(BaseModel):
    """单路召回（keyword / vector）的返回结果。"""
    source: str
    documents: list[SearchDocument] = Field(default_factory=list)
    total_hits: int = 0


class SearchRequest(BaseModel):
    """HTTP 搜索请求入参（FastAPI 端点）。"""
    query: str = Field(min_length=1)
    user_id: str = "demo-user"
    session_id: str = "demo-session"


class ResumeRequest(BaseModel):
    """人工确认导出信息后恢复 Agent 的请求参数。"""
    user_id: str
    session_id: str
    confirmed: bool
    destination: str = ""
    comment: str = ""


class ToolTrace(BaseModel):
    """一次工具调用及其结果摘要。"""
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_preview: str = ""


class HumanPrompt(BaseModel):
    """HITL 暂停时展示给用户的确认内容。"""
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    message: str = ""


class SearchResponse(BaseModel):
    """Agent 查询响应，包含回答、文档证据、工具轨迹和待用户确认信息。"""
    query: str
    session_id: str
    # fast_path 表示未调用 LLM；agent 表示走了工具循环。
    execution_mode: Literal["agent", "fast_path"] = "agent"
    status: Literal["completed", "waiting_user"] = "completed"
    answer: str = ""
    documents: list[SearchDocument] = Field(default_factory=list)
    total: int = 0
    tool_calls: list[ToolTrace] = Field(default_factory=list)
    human_prompt: HumanPrompt | None = None
