from typing import Any

from elasticsearch import AsyncElasticsearch

from ai_agent_search.config import settings

# 全局单例连接，应用期间共享同一个连接池
_client: AsyncElasticsearch | None = None


async def get_es_client() -> AsyncElasticsearch:
    """懒加载 ES 异步客户端单例。"""
    global _client
    if _client is None:
        _client = AsyncElasticsearch(
            hosts=settings.elasticsearch.hosts,
            basic_auth=(settings.elasticsearch.username, settings.elasticsearch.password),
        )
    return _client


async def close_es_client() -> None:
    """显式关闭 ES 客户端并重置单例，CLI / FastAPI 退出时调用。"""
    global _client
    if _client is not None:
        await _client.close()
        _client = None


async def search(
    index: str,
    body: dict[str, Any],
    from_: int = 0,
    size: int = 50,
) -> dict[str, Any]:
    """ES 搜索薄封装：执行查询并直接返回 response.body dict。"""
    client = await get_es_client()
    response = await client.search(index=index, body=body, from_=from_, size=size)
    return response.body
