"""
Hybrid retriever backed by Qdrant: BM25 + dense vectors, fused with RRF, then
reranked by a cross-encoder.

Pipeline for one query
----------------------
1. Encode the query twice: dense (bge, with the BGE query prefix, cached) and
   sparse (BM25 term weights, ``app.rag.sparse``).
2. Ask Qdrant for ``retrieval_prefetch_k`` candidates from each index and fuse
   the two ranked lists with Reciprocal Rank Fusion (server-side, one call).
   ``mode="dense"`` / ``"sparse"`` skip fusion — used by the eval to measure
   each retriever on its own.
3. Optionally rerank the fused candidates with a cross-encoder and keep the
   top ``k``.

Why hybrid: dense vectors catch paraphrases ("heart attack" ≈ "myocardial
infarction"); BM25 catches exact rare tokens that embeddings blur (model
names, acronyms, gene names, numbers).  RRF needs no score calibration
between the two.  The reranker then fixes ordering within the candidate set.

Scoping
-------
- ``session_id`` set   → only that session's chunks.
- ``source_urls`` set  → only those sources (OR-ed with session_id).
- ``doc_types`` set    → only those payload doc_types.
- nothing set          → the whole knowledge base (cross-session memory).
"""

from __future__ import annotations

import logging
import time

from qdrant_client import models as qdrant_models

from app.config import Settings, get_settings
from app.db.qdrant.client import DENSE_VECTOR, SPARSE_VECTOR, get_qdrant_client
from app.observability.usage import record_tool
from app.rag.embedder import get_embedder
from app.rag.reranker import get_reranker
from app.rag.schemas import RetrievalQuery, RetrievalResult
from app.rag.sparse import encode_query

logger = logging.getLogger(__name__)


async def retrieve(
    query: RetrievalQuery,
    *,
    settings: Settings | None = None,
    collection_name: str | None = None,
) -> list[RetrievalResult]:
    """Search the knowledge base for chunks relevant to ``query``.

    Returns up to ``query.k`` results, best first.  ``score`` is the reranker
    probability when reranking ran, else the retrieval score.
    """
    settings = settings or get_settings()
    collection = collection_name or settings.qdrant_collection_name
    mode = (query.mode or settings.retrieval_mode).lower()
    rerank = settings.rerank_enabled if query.rerank is None else query.rerank
    # Fetch a wider candidate pool when reranking so the cross-encoder has room to reorder.
    limit = max(query.k, settings.retrieval_prefetch_k) if rerank else query.k

    start = time.monotonic()
    query_filter = _build_filter(query)
    client = get_qdrant_client()

    if mode == "sparse":
        response = await client.query_points(
            collection_name=collection,
            query=encode_query(query.text),
            using=SPARSE_VECTOR,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
    else:
        dense = await get_embedder().embed_query(query.text)
        if mode == "dense":
            response = await client.query_points(
                collection_name=collection,
                query=dense,
                using=DENSE_VECTOR,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )
        else:  # hybrid
            prefetch_k = max(limit, settings.retrieval_prefetch_k)
            response = await client.query_points(
                collection_name=collection,
                prefetch=[
                    # The filter is set on each prefetch: fusion only re-ranks what
                    # the prefetches return, so scoping must happen there.
                    qdrant_models.Prefetch(
                        query=dense, using=DENSE_VECTOR, filter=query_filter, limit=prefetch_k
                    ),
                    qdrant_models.Prefetch(
                        query=encode_query(query.text), using=SPARSE_VECTOR,
                        filter=query_filter, limit=prefetch_k,
                    ),
                ],
                query=qdrant_models.FusionQuery(fusion=qdrant_models.Fusion.RRF),
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )

    results = [_point_to_result(p) for p in response.points]
    record_tool(f"retrieve_{mode}", latency_s=time.monotonic() - start)

    if rerank and results:
        results = await _rerank(query.text, results)

    return results[: query.k]


async def _rerank(text: str, results: list[RetrievalResult]) -> list[RetrievalResult]:
    """Rerank in place; on failure keep the fused order rather than losing the results.

    A missing or broken reranker model must not take retrieval down with it.
    ``rerank_score`` stays ``None`` in that case, which is also what the memory
    layer checks before claiming a query is already covered.
    """
    start = time.monotonic()
    try:
        reranker = await get_reranker()
        scores = await reranker.score(text, [r.text for r in results])
    except Exception as exc:
        logger.warning("Reranking unavailable; returning fused order. error=%s", exc)
        return results

    for r, s in zip(results, scores, strict=True):
        r.rerank_score = s
        r.score = s
    record_tool("rerank", latency_s=time.monotonic() - start)
    return sorted(results, key=lambda r: r.score, reverse=True)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _build_filter(query: RetrievalQuery) -> qdrant_models.Filter | None:
    must: list[qdrant_models.Condition] = []
    scope: list[qdrant_models.Condition] = []

    if query.session_id:
        scope.append(
            qdrant_models.FieldCondition(
                key="session_id", match=qdrant_models.MatchValue(value=query.session_id)
            )
        )
    if query.source_urls:
        scope.append(
            qdrant_models.FieldCondition(
                key="source_url", match=qdrant_models.MatchAny(any=list(query.source_urls))
            )
        )
    if len(scope) == 1:
        must.append(scope[0])
    elif scope:
        must.append(qdrant_models.Filter(should=scope))

    if query.doc_types:
        must.append(
            qdrant_models.FieldCondition(
                key="doc_type", match=qdrant_models.MatchAny(any=list(query.doc_types))
            )
        )
    return qdrant_models.Filter(must=must) if must else None


def _point_to_result(point: qdrant_models.ScoredPoint) -> RetrievalResult:
    payload = point.payload or {}
    return RetrievalResult(
        text=str(payload.get("text", "")),
        source_url=str(payload.get("source_url", "")),
        score=float(point.score),
        chunk_index=int(payload.get("chunk_index", 0)),
        session_id=str(payload.get("session_id", "")),
        doc_type=str(payload.get("doc_type", "")),
        title=str(payload.get("title", "")),
        point_id=str(point.id),
        retrieval_score=float(point.score),
    )
