import asyncio
import sys

from ai_agent_search.agents.graph import compile_workflow
from ai_agent_search.main import build_initial_state
from ai_agent_search.retrieval.es_client import close_es_client


async def run_cli(query: str, user_id: str = "cli-user", session_id: str = "cli-session") -> None:
    """CLI 模式下执行一次搜索：构建工作流 → 执行 → 打印结果 → 关闭 ES 连接。"""
    workflow = compile_workflow()

    initial_state = build_initial_state(query=query, user_id=user_id, session_id=session_id)

    print(f"\n{'=' * 60}")
    print(f"Query: {query}")
    print(f"{'=' * 60}")

    final_state = await workflow.ainvoke(initial_state)

    # 显式关闭 ES 客户端，避免 Unclosed client session 警告
    await close_es_client()

    print(f"\nQuery Type: {final_state.get('query_type', 'unknown')}")
    print(f"Cache Hit: {final_state.get('cache_hit', False)}")

    intents = final_state.get("intents", [])
    if intents:
        print("\nIntents:")
        for intent in intents:
            print(f"  - {intent.intent_type.value}: {intent.slots}")

    documents = final_state.get("final_documents", [])
    print(f"\nResults ({len(documents)} documents):")
    for doc in documents:
        print(f"  [{doc.object_type.value}] {doc.name}")
        print(f"    编码: {doc.encoding}")
        print(f"    描述: {doc.description}")
        print(f"    Source: {doc.source} | Score: {doc.score:.4f}")

    answer = final_state.get("answer", "")
    if answer:
        print(f"\nAI Answer:\n{answer}")

    print(f"\n{'=' * 60}\n")


def main():
    """CLI 入口：解析命令行参数中的查询串，交由 run_cli 异步执行。"""
    if len(sys.argv) < 2:
        print("Usage: python -m ai_agent_search <query>")
        print("\nExample:")
        print("  python -m ai_agent_search '126325485758'")
        print("  python -m ai_agent_search '查询名称包含1440的采购订单'")
        print("  python -m ai_agent_search '查询A企业的采购和供应订单'")
        sys.exit(1)

    query = " ".join(sys.argv[1:])
    asyncio.run(run_cli(query))


if __name__ == "__main__":
    main()
