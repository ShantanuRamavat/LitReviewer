"""
Small async key/value cache for repeated web searches and embeddings.

Backend selection
-----------------
- Redis, when ``init_redis_client()`` has run (the API process).
- An in-process TTL dict otherwise (eval scripts, MCP server, unit tests).

Values are strings.  Callers serialise (JSON for search results, base64
float32 for embedding vectors).  The cache never raises: a Redis failure is
logged and treated as a miss so caching can only ever save work.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import time
from collections import OrderedDict

import numpy as np

from app.config import get_settings

logger = logging.getLogger(__name__)

_MEMORY_MAX_ITEMS = 50_000
_memory: OrderedDict[str, tuple[float, str]] = OrderedDict()

stats: dict[str, int] = {"hits": 0, "misses": 0}


def make_key(namespace: str, *parts: str) -> str:
    """Stable cache key: ``lr:<namespace>:<sha256(parts)>``."""
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()
    return f"lr:{namespace}:{digest}"


def _redis():  # type: ignore[no-untyped-def]
    try:
        from app.db.redis.client import get_redis_client  # noqa: PLC0415

        return get_redis_client()
    except RuntimeError:
        return None


async def cache_get(key: str) -> str | None:
    if not get_settings().cache_enabled:
        return None
    value: str | None = None
    client = _redis()
    if client is not None:
        try:
            value = await client.get(key)
        except Exception as exc:  # pragma: no cover - network failure path
            logger.warning("Redis cache get failed; treating as miss.", extra={"error": str(exc)})
    else:
        entry = _memory.get(key)
        if entry is not None:
            expires, stored = entry
            if expires > time.time():
                _memory.move_to_end(key)
                value = stored
            else:
                _memory.pop(key, None)
    stats["hits" if value is not None else "misses"] += 1
    return value


async def cache_set(key: str, value: str, ttl_seconds: int) -> None:
    if not get_settings().cache_enabled:
        return
    client = _redis()
    if client is not None:
        try:
            await client.set(key, value, ex=ttl_seconds)
        except Exception as exc:  # pragma: no cover
            logger.warning("Redis cache set failed.", extra={"error": str(exc)})
        return
    _memory[key] = (time.time() + ttl_seconds, value)
    _memory.move_to_end(key)
    while len(_memory) > _MEMORY_MAX_ITEMS:
        _memory.popitem(last=False)


def clear_memory_cache() -> None:
    _memory.clear()
    stats.update(hits=0, misses=0)


# ---- vector (de)serialisation ------------------------------------------------


def encode_vector(vector: list[float]) -> str:
    return base64.b64encode(np.asarray(vector, dtype=np.float32).tobytes()).decode("ascii")


def decode_vector(value: str) -> list[float]:
    return np.frombuffer(base64.b64decode(value), dtype=np.float32).tolist()
