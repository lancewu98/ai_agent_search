import hashlib
from typing import Any

from ai_agent_search.config import settings

_memory_cache: dict[str, Any] = {}


def _build_cache_key(query: str, user_id: str, session_id: str) -> str:
    raw = f"{query}-{user_id}-{session_id}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def intent_cache_get(
    query: str, user_id: str, session_id: str
) -> list[str] | None:
    key = _build_cache_key(query, user_id, session_id)
    return _memory_cache.get(key)


def intent_cache_set(
    query: str,
    user_id: str,
    session_id: str,
    search_objects: list[str],
) -> None:
    key = _build_cache_key(query, user_id, session_id)
    _memory_cache[key] = search_objects


def intent_cache_clear() -> None:
    _memory_cache.clear()
