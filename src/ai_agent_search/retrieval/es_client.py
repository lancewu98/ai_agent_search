from typing import Any

from elasticsearch import AsyncElasticsearch

from ai_agent_search.config import settings

_client: AsyncElasticsearch | None = None


async def get_es_client() -> AsyncElasticsearch:
    global _client
    if _client is None:
        _client = AsyncElasticsearch(
            hosts=settings.elasticsearch.hosts,
            basic_auth=(settings.elasticsearch.username, settings.elasticsearch.password),
        )
    return _client


async def close_es_client() -> None:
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
    client = await get_es_client()
    response = await client.search(index=index, body=body, from_=from_, size=size)
    return response.body
