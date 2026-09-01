from ai_agent_search.agents.state import SearchState


async def auth_agent(state: SearchState) -> dict:
    return {"auth_passed": True}
