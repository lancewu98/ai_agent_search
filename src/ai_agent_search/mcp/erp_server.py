from mcp.server.fastmcp import FastMCP

mcp = FastMCP("enterprise-erp")

_SUPPLIER_STATUS = {
    "A企业": "长期合作供应商，履约评级 A，常规交付周期 7 天。",
    "B企业": "合作供应商，履约评级 B，常规交付周期 12 天。",
}

_APPROVAL_STATUS = {
    "po-001": "已通过采购审批。",
    "po-002": "待采购总监审批。",
    "so-001": "已通过供应订单审批。",
}


@mcp.tool()
def get_supplier_status(supplier: str) -> str:
    """查询供应商在 ERP 中的合作状态、履约评级和交付周期。"""
    name = supplier.strip()
    status = _SUPPLIER_STATUS.get(name, "合作状态正常，实时信息需在 ERP 中进一步确认。")
    return f"{name}：{status}"


@mcp.tool()
def get_approval_status(order_id: str) -> str:
    """查询指定订单在 ERP 中的审批状态，例如 po-001。"""
    normalized_id = order_id.strip().lower()
    status = _APPROVAL_STATUS.get(normalized_id, "当前未查询到审批记录，状态为待确认。")
    return f"订单 {order_id} 的审批状态：{status}"


if __name__ == "__main__":
    mcp.run()
