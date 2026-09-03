import hashlib
from typing import Any

# 内存缓存存储（可替换为 Redis 实现）
_memory_cache: dict[str, Any] = {}


def _build_cache_key(query: str, user_id: str, session_id: str) -> str:
    """用 query + user_id + session_id 的 MD5 作为缓存 key。"""
    raw = f"{query}-{user_id}-{session_id}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def intent_cache_get(
    query: str, user_id: str, session_id: str
) -> list[str] | None:
    """查询意图缓存，未命中返回 None。"""
    key = _build_cache_key(query, user_id, session_id)
    return _memory_cache.get(key)


def intent_cache_set(
    query: str,
    user_id: str,
    session_id: str,
    search_objects: list[str],
) -> None:
    """写入意图缓存。"""
    key = _build_cache_key(query, user_id, session_id)
    _memory_cache[key] = search_objects


def intent_cache_clear() -> None:
    """清空所有意图缓存。"""
    _memory_cache.clear()
