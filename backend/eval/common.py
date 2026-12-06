"""
Shared plumbing for the evaluation suites.

- ``services()``        — start the same resources the API lifespan starts
  (LLM, embedder, reranker, Qdrant), without Postgres or Redis.
- ``patch_settings()``  — temporarily override settings via env vars.  Every
  module reads ``get_settings()`` lazily, so clearing the lru_cache is enough
  for the override to take effect; the previous values are restored on exit.
- ``write_json()``      — atomic, incremental result writing.
- ``run_workflow()``    — one workflow run with usage/latency captured.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings
from app.db.qdrant.client import close_qdrant_client, ensure_collection_exists, init_qdrant_client
from app.llm import close_llm_client, get_llm_client, init_llm_client
from app.llm.registry import clear_model_cache
from app.rag import close_embedder, init_embedder
from app.rag.memory import drain_background_tasks
from app.rag.reranker import close_reranker, init_reranker

logger = logging.getLogger(__name__)


@contextmanager
def patch_settings(**overrides: Any) -> Generator[Settings, None, None]:
    """Override settings by env var for the duration of the block.

    Keys are field names (``max_iterations``), values are stringified.  Dicts
    and lists are JSON-encoded so pydantic-settings parses them back.
    """
    previous: dict[str, str | None] = {}
    for key, value in overrides.items():
        env = key.upper()
        previous[env] = os.environ.get(env)
        os.environ[env] = json.dumps(value) if isinstance(value, (dict, list)) else str(value)
    get_settings.cache_clear()
    clear_model_cache()
    try:
        yield get_settings()
    finally:
        for env, old in previous.items():
            if old is None:
                os.environ.pop(env, None)
            else:
                os.environ[env] = old
        get_settings.cache_clear()
        clear_model_cache()


@asynccontextmanager
async def services(
    settings: Settings | None = None,
    *,
    need_llm: bool = True,
    need_embedder: bool = True,
    qdrant_location: str | None = None,
    collections: list[str] | None = None,
) -> AsyncGenerator[Settings, None]:
    """Initialise the services an eval run needs and tear them down after."""
    settings = settings or get_settings()

    if need_llm:
        init_llm_client(settings)
        client = get_llm_client()
        logger.info("Eval: LLM ready (%s / %s).", client.provider_name, client.model_name)

    qdrant_ready = False
    try:
        init_qdrant_client(settings, location=qdrant_location)
        for collection in collections or [settings.qdrant_collection_name]:
            await ensure_collection_exists(settings, collection)
        qdrant_ready = True
        logger.info("Eval: Qdrant ready (%s).", qdrant_location or settings.qdrant_url)
    except Exception as exc:
        logger.warning("Eval: Qdrant unavailable — retrieval will return nothing. %s", exc)

    if need_embedder:
        await init_embedder(settings)
        logger.info("Eval: embedder ready (%s).", settings.embedding_model)
        if settings.rerank_enabled:
            try:
                await init_reranker(settings.reranker_model)
                logger.info("Eval: reranker ready (%s).", settings.reranker_model)
            except Exception as exc:
                logger.warning("Eval: reranker unavailable: %s", exc)

    try:
        yield settings
    finally:
        await drain_background_tasks()
        close_reranker()
        if need_embedder:
            close_embedder()
        if qdrant_ready:
            await close_qdrant_client()
        if need_llm:
            close_llm_client()
        logger.info("Eval: services closed.")


def write_json(payload: Any, path: str | Path) -> None:
    """Write ``payload`` as JSON atomically (so a crash cannot truncate results)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    tmp.replace(target)


async def run_workflow(query: str, *, mode: str = "general", workflow: Any = None) -> Any:
    """Run one workflow end-to-end; returns the ``WorkflowOutput``.

    Reports are not written to memory during evals so one run cannot
    contaminate the next.
    """
    from app.graph.workflow import ResearchWorkflow  # noqa: PLC0415

    workflow = workflow or ResearchWorkflow(remember_reports=False)
    return await workflow.run(query=query, session_id=str(uuid.uuid4()), mode=mode)


def load_queries(limit: int | None = None, path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load the report-level benchmark queries (``eval/queries.json``)."""
    target = Path(path) if path else Path(__file__).parent / "queries.json"
    with target.open(encoding="utf-8") as f:
        rows: list[dict[str, Any]] = json.load(f)
    return rows[:limit] if limit else rows


def summarise_usage(usage: dict[str, Any]) -> dict[str, Any]:
    """Flatten a usage summary to the fields the eval tables print."""
    return {
        "cost_usd": usage.get("total_cost_usd"),
        "cost_complete": usage.get("cost_complete", False),
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "llm_calls": usage.get("llm_calls", 0),
        "tool_calls": usage.get("tool_calls", 0),
        "cache_hits": usage.get("cache_hits", 0),
        "wall_seconds": usage.get("wall_seconds", 0.0),
    }


def mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


async def gather_limited(coros: list[Any], limit: int = 3) -> list[Any]:
    """Run coroutines with bounded concurrency (provider rate limits)."""
    semaphore = asyncio.Semaphore(limit)

    async def _run(coro: Any) -> Any:
        async with semaphore:
            return await coro

    return await asyncio.gather(*[_run(c) for c in coros], return_exceptions=True)
