import asyncio
import sys

from ai_agent_search.agents.graph import (
    build_search_response,
    resume_agent_turn,
    run_agent_turn,
)
from ai_agent_search.main import create_app_graph
from ai_agent_search.mcp.mcp_tools import close_mcp_tool_manager
from ai_agent_search.retrieval.es_client import close_es_client


def _print_response(response) -> None:
    print(f"\nStatus: {response.status}")
    if response.answer:
        print(f"\nAI Answer:\n{response.answer}")
    if response.documents:
        print(f"\nDocuments ({response.total}):")
        for document in response.documents:
            print(f"  [{document.object_type.value}] {document.name}")
            print(f"    编码: {document.encoding}")
            print(f"    描述: {document.description}")
    if response.tool_calls:
        print("\nTool Calls:")
        for trace in response.tool_calls:
            print(f"  - {trace.tool_name} {trace.arguments}")


async def run_cli(query: str, user_id: str = "cli-user", session_id: str = "cli-session") -> None:
    """CLI 模式执行 Agent；导出前会在终端询问是否导出以及导出目录。"""
    graph = await create_app_graph()
    try:
        output, config = await run_agent_turn(graph, query, user_id, session_id)
        response = build_search_response(output, query, session_id)

        while response.status == "waiting_user":
            prompt = response.human_prompt
            print(f"\n需要用户确认：{prompt.message if prompt else '是否导出查询结果？'}")
            # 终端里由用户决定是否导出；确认后再询问目标目录，模拟真实审批流。
            decision = input("是否导出？[y/N]: ").strip().lower()
            confirmed = decision in {"y", "yes"}
            destination = ""
            if confirmed:
                destination = input("导出目录（留空使用 exports）: ").strip()
            output = await resume_agent_turn(
                graph,
                config,
                confirmed=confirmed,
                destination=destination,
                comment="CLI 导出确认",
            )
            response = build_search_response(output, query, session_id)

        _print_response(response)
    finally:
        await close_mcp_tool_manager()
        await close_es_client()


def main() -> None:
    """CLI 入口：python -m ai_agent_search "查询内容"。"""
    if len(sys.argv) < 2:
        print("Usage: python -m ai_agent_search <query>")
        print("\nExample:")
        print("  python -m ai_agent_search '126325485758'")
        print("  python -m ai_agent_search '查询A企业的采购订单'")
        print("  python -m ai_agent_search '导出A企业的采购订单到 reports/2026'")
        print("  python -m ai_agent_search '查询 po-002 的审批状态'")
        sys.exit(1)

    asyncio.run(run_cli(" ".join(sys.argv[1:])))


if __name__ == "__main__":
    main()
