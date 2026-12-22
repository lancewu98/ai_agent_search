import json
import sys
from pathlib import Path

import pytest

from ai_agent_search.config import settings
from ai_agent_search.core.models import RecallResult, SearchDocument
from ai_agent_search.mcp import mcp_tools
from ai_agent_search.tools import export_tools, order_tools


async def test_search_orders_tool_serializes_filtered_documents(monkeypatch):
    documents = [
        SearchDocument(
            doc_id="po-001",
            name="采购订单202608241349",
            encoding="126325483658",
            description="A企业的钢铁基体采购订单",
            object_type="purchase_order",
            metadata={"enterprise": "A企业"},
        ),
        SearchDocument(
            doc_id="po-002",
            name="采购订单202608241440",
            encoding="126325485758",
            description="B企业的黄铜基体采购订单",
            object_type="purchase_order",
            metadata={"enterprise": "B企业"},
        ),
    ]

    async def fake_parallel_recall(query, object_type=None, top_k=None):
        return RecallResult(source="hybrid_rrf", documents=documents, total_hits=2)

    monkeypatch.setattr(order_tools, "parallel_recall", fake_parallel_recall)

    raw_result = await order_tools.search_orders.ainvoke(
        {"query": "钢铁", "enterprise": "A企业"}
    )
    payload = json.loads(raw_result)

    assert payload["returned"] == 1
    assert payload["documents"][0]["doc_id"] == "po-001"


async def test_mcp_manager_discovers_and_calls_erp_tools():
    manager = mcp_tools.MCPToolManager()
    server_path = Path(mcp_tools.__file__).with_name("erp_server.py")
    try:
        names = await manager.register_server("erp", sys.executable, [str(server_path)])
        tools = manager.as_langchain_tools()
        tool_names = [item.name for item in tools]
        supplier_tool = next(item for item in tools if item.name == "erp_get_supplier_status")

        result = await supplier_tool.ainvoke({"supplier": "A企业"})

        assert "erp.get_supplier_status" in names
        assert "erp_get_supplier_status" in tool_names
        assert "A企业" in result
    finally:
        await manager.close_all()


def test_export_dir_cannot_escape_configured_root(tmp_path, monkeypatch):
    monkeypatch.setattr(settings.export, "root_dir", str(tmp_path))

    with pytest.raises(ValueError):
        export_tools._resolve_export_dir("../outside")
