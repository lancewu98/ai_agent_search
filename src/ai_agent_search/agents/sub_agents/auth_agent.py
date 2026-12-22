from ai_agent_search.agents.state import SearchState


async def auth_agent(state: SearchState) -> dict:
    """
    鉴权节点：当前为占位实现（恒返回通过），可扩展为对接企业 SSO / 权限中心。

    真实鉴权失败时返回 {"auth_passed": False}，后续条件边会直接结束工作流。
    """
    return {"auth_passed": True}
