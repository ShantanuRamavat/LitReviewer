"""
End-to-end retrieval against a real (in-process) Qdrant.

Uses ``AsyncQdrantClient(location=":memory:")``, so this exercises the actual
collection schema (named ``dense`` + ``bm25`` vectors), the real upsert path
and the real RRF fusion query — no Docker, no network, no model downloads.

The embedder and reranker are deterministic stubs: embeddings are bag-of-words
vectors (shared vocabulary → high cosine similarity) and the reranker scores
by token overlap.  That is enough to assert ranking behaviour without pulling
a 1.3 GB model into a unit-test run.
"""

from __future__ import annotations

import math

import pytest

from app.config import get_settings
from app.db.qdrant.client import (
    close_qdrant_client,
    ensure_collection_exists,
    init_qdrant_client,
)
from app.rag.ingestion import ingest_documents
from app.rag.retriever import retrieve
from app.rag.schemas import DocumentInput, RetrievalQuery
from app.rag.sparse import tokenize

COLLECTION = "test_kb"
DIMENSIONS = 1024

CORPUS = [
    (
        "https://a.example/surface-code",
        "Surface code quantum error correction",
        "The surface code is a topological quantum error correcting code defined on a two dimensional "
        "lattice of physical qubits. It is the leading candidate for fault tolerant quantum computing "
        "because it tolerates relatively high physical error rates.",
    ),
    (
        "https://b.example/transmon",
        "Transmon qubit hardware",
        "Transmon qubits are superconducting circuits operated inside dilution refrigerators at "
        "millikelvin temperatures. Google and IBM both build processors from transmon qubits.",
    ),
    (
        "https://c.example/bm25",
        "Okapi BM25 ranking",
        "BM25 is a lexical ranking function that scores documents using term frequency, inverse "
        "document frequency and document length normalisation. It remains a strong sparse retrieval "
        "baseline for keyword queries.",
    ),
    (
        "https://d.example/rrf",
        "Reciprocal rank fusion",
        "Reciprocal rank fusion combines several ranked result lists by summing the reciprocal of each "
        "document's rank. It needs no score calibration between the retrievers it merges.",
    ),
    (
        "https://e.example/report",
        "Past report section",
        "Synthesis. Earlier work in this knowledge base established that hybrid retrieval outperforms "
        "either dense or sparse retrieval alone on keyword heavy academic queries.",
    ),
]


class _FakeEmbedder:
    """Bag-of-words embeddings: deterministic, no model, cosine-meaningful."""

    def __init__(self) -> None:
        self.calls = 0

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * DIMENSIONS
        for token in tokenize(text):
            vector[hash(token) % DIMENSIONS] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(t) for t in texts]

    async def embed_query(self, query: str) -> list[float]:
        self.calls += 1
        return self._vector(query)


class _FakeReranker:
    model_name = "stub"

    async def score(self, query: str, passages: list[str], batch_size: int = 16) -> list[float]:
        query_tokens = set(tokenize(query))
        scores = []
        for passage in passages:
            tokens = set(tokenize(passage))
            overlap = len(query_tokens & tokens) / (len(query_tokens) or 1)
            scores.append(min(0.99, overlap))
        return scores


@pytest.fixture
async def kb(monkeypatch: pytest.MonkeyPatch):
    """In-memory Qdrant with the corpus ingested and stubbed models."""
    monkeypatch.setenv("RETRIEVAL_PREFETCH_K", "10")
    get_settings.cache_clear()
    settings = get_settings()

    embedder = _FakeEmbedder()
    monkeypatch.setattr("app.rag.ingestion.get_embedder", lambda: embedder)
    monkeypatch.setattr("app.rag.retriever.get_embedder", lambda: embedder)

    async def _reranker():
        return _FakeReranker()

    monkeypatch.setattr("app.rag.retriever.get_reranker", _reranker)

    init_qdrant_client(settings, location=":memory:")
    await ensure_collection_exists(settings, COLLECTION)
    docs = [
        DocumentInput(
            text=text,
            source_url=url,
            title=title,
            doc_type="report" if url.endswith("report") else "web",
        )
        for url, title, text in CORPUS
    ]
    summary = await ingest_documents(
        docs, "test-session", settings=settings, collection_name=COLLECTION
    )
    assert summary.ingested == len(CORPUS), summary.errors
    try:
        yield embedder
    finally:
        await close_qdrant_client()


async def _search(**kwargs) -> list:
    return await retrieve(RetrievalQuery(**kwargs), collection_name=COLLECTION)


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid"])
async def test_every_mode_finds_the_right_document(kb, mode: str) -> None:
    hits = await _search(text="surface code fault tolerant lattice", k=3, mode=mode, rerank=False)
    assert hits, f"{mode} returned nothing"
    assert "surface-code" in hits[0].source_url


async def test_sparse_mode_matches_rare_exact_terms(kb) -> None:
    hits = await _search(text="BM25", k=3, mode="sparse", rerank=False)
    assert hits and "bm25" in hits[0].source_url


async def test_hybrid_returns_fused_candidates_from_both_retrievers(kb) -> None:
    hits = await _search(
        text="reciprocal rank fusion ranked lists", k=5, mode="hybrid", rerank=False
    )
    urls = [h.source_url for h in hits]
    assert "https://d.example/rrf" in urls
    assert all(h.retrieval_score >= 0 for h in hits)


async def test_reranker_sets_calibrated_scores_and_reorders(kb) -> None:
    unranked = await _search(
        text="millikelvin dilution refrigerator transmon", k=5, mode="hybrid", rerank=False
    )
    ranked = await _search(
        text="millikelvin dilution refrigerator transmon", k=5, mode="hybrid", rerank=True
    )
    assert all(h.rerank_score is None for h in unranked)
    assert all(0.0 <= h.rerank_score <= 1.0 for h in ranked)
    assert ranked == sorted(ranked, key=lambda h: h.score, reverse=True)
    assert "transmon" in ranked[0].source_url


async def test_doc_type_filter_scopes_results(kb) -> None:
    reports = await _search(
        text="hybrid retrieval knowledge base", k=5, doc_types=["report"], rerank=False
    )
    assert reports and {h.doc_type for h in reports} == {"report"}

    web = await _search(
        text="hybrid retrieval knowledge base", k=5, doc_types=["web"], rerank=False
    )
    assert web and "report" not in {h.doc_type for h in web}


async def test_source_url_filter_scopes_results(kb) -> None:
    hits = await _search(
        text="quantum", k=5, source_urls=["https://b.example/transmon"], rerank=False
    )
    assert hits and {h.source_url for h in hits} == {"https://b.example/transmon"}


async def test_payload_fields_are_returned(kb) -> None:
    hits = await _search(text="surface code", k=1, rerank=False)
    hit = hits[0]
    assert hit.title and hit.text and hit.point_id
    assert hit.session_id == "test-session"
    assert hit.doc_type == "web"


async def test_k_is_respected(kb) -> None:
    assert len(await _search(text="quantum qubits", k=2, rerank=False)) <= 2


async def test_reingestion_is_idempotent_and_skips_embedding(kb) -> None:
    settings = get_settings()
    docs = [
        DocumentInput(text=text, source_url=url, title=title, doc_type="web")
        for url, title, text in CORPUS[:2]
    ]
    before = kb.calls
    summary = await ingest_documents(
        docs, "test-session", settings=settings, collection_name=COLLECTION
    )
    assert summary.skipped == 2
    assert summary.total_chunks == 0
    assert kb.calls == before, "already-stored chunks must not be re-embedded"


async def test_same_web_source_is_shared_across_sessions(kb) -> None:
    """Web memory is content-addressed, so another session does not duplicate it."""
    settings = get_settings()
    docs = [
        DocumentInput(
            text=CORPUS[0][2], source_url=CORPUS[0][0], title=CORPUS[0][1], doc_type="web"
        )
    ]
    summary = await ingest_documents(
        docs, "another-session", settings=settings, collection_name=COLLECTION
    )
    assert summary.skipped == 1


async def test_memory_recall_reports_coverage(kb, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.rag import memory

    monkeypatch.setenv("MEMORY_MIN_HITS", "1")
    monkeypatch.setenv("MEMORY_MIN_RERANK_SCORE", "0.2")
    get_settings.cache_clear()
    monkeypatch.setattr(memory, "retrieve", lambda q: retrieve(q, collection_name=COLLECTION))

    covered = await memory.recall("surface code lattice physical qubits")
    assert covered.hits and covered.strong_hits >= 1
    assert covered.covered is True

    missing = await memory.recall("mRNA lipid nanoparticle vaccine manufacturing")
    assert missing.covered is False


async def test_memory_disabled_short_circuits(kb, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.rag import memory

    monkeypatch.setenv("MEMORY_ENABLED", "false")
    get_settings.cache_clear()
    result = await memory.recall("surface code")
    assert result.hits == [] and result.covered is False
