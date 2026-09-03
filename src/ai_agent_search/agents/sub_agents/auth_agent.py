from ai_agent_search.agents.state import SearchState


async def auth_agent(state: SearchState) -> dict:
    """鉴权节点：当前为占位实现（恒返回通过），可扩展为对接企业 SSO / 权限中心。"""
    return {"auth_passed": True}
