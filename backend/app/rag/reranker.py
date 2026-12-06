"""
Cross-encoder reranker (default: BAAI/bge-reranker-base).

Bi-encoder retrieval (dense) and BM25 (sparse) score the query and document
independently.  A cross-encoder reads the (query, passage) pair together, so
it is far more precise — but too slow to run over the whole corpus.  We use it
only on the ~30 fused candidates returned by hybrid search.

Scores are passed through a sigmoid so they land in [0, 1]; the memory layer
uses that scale to decide whether a question is "already known".

The model is loaded lazily on first use (or eagerly via ``init_reranker``) in
a worker thread so the event loop never blocks.
"""

from __future__ import annotations

import asyncio
import logging
import math
from functools import partial

from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

_reranker: Reranker | None = None
_lock = asyncio.Lock()


class Reranker:
    def __init__(self, model_name: str, model: CrossEncoder) -> None:
        self.model_name = model_name
        self._model = model

    async def score(self, query: str, passages: list[str], batch_size: int = 16) -> list[float]:
        """Return a relevance probability in [0, 1] for each passage."""
        if not passages:
            return []
        loop = asyncio.get_running_loop()
        logits = await loop.run_in_executor(
            None,
            partial(
                self._model.predict,
                [(query, p) for p in passages],
                batch_size=batch_size,
                show_progress_bar=False,
                activation_fn=_identity,
            ),
        )
        return [1.0 / (1.0 + math.exp(-float(x))) for x in logits]


def _identity(x):  # type: ignore[no-untyped-def]
    return x


async def init_reranker(model_name: str) -> Reranker:
    """Load the cross-encoder once (thread-pool) and cache it."""
    global _reranker
    async with _lock:
        if _reranker is None or _reranker.model_name != model_name:
            loop = asyncio.get_running_loop()
            model = await loop.run_in_executor(
                None, lambda: CrossEncoder(model_name, max_length=512)
            )
            _reranker = Reranker(model_name, model)
            logger.info("Reranker initialised.", extra={"model": model_name})
    return _reranker


async def get_reranker() -> Reranker:
    from app.config import get_settings  # noqa: PLC0415

    if _reranker is not None:
        return _reranker
    return await init_reranker(get_settings().reranker_model)


def close_reranker() -> None:
    global _reranker
    _reranker = None
