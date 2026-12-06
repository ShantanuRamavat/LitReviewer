"""
The retrieval eval harness, run end-to-end offline.

A synthetic corpus is generated from the test set (one passage containing each
question's answer, plus same-domain distractors), ingested into an in-process
Qdrant, and measured with ``run_retrieval_eval``.  This checks the harness
mechanics — corpus build, per-config measurement, recall/MRR maths, headline
deltas — not retrieval quality itself, which needs a real corpus and real
embeddings.
"""

from __future__ import annotations

import json
import math

import pytest

from app.config import get_settings
from app.db.qdrant.client import close_qdrant_client, init_qdrant_client
from app.rag.sparse import tokenize
from eval.retrieval import load_questions, run_retrieval_eval

COLLECTION = "test_eval_kb"
DIMENSIONS = 1024
N_QUESTIONS = 8


class _FakeEmbedder:
    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * DIMENSIONS
        for token in tokenize(text):
            vector[hash(token) % DIMENSIONS] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    async def embed_query(self, query: str) -> list[float]:
        return self._vector(query)


class _FakeReranker:
    model_name = "stub"

    async def score(self, query: str, passages: list[str], batch_size: int = 16) -> list[float]:
        query_tokens = set(tokenize(query))
        return [
            min(0.99, len(query_tokens & set(tokenize(p))) / (len(query_tokens) or 1))
            for p in passages
        ]


@pytest.fixture
async def synthetic_corpus(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """A JSONL corpus with one answer-bearing passage per question, plus distractors."""
    questions = load_questions(N_QUESTIONS)
    lines = []
    for q in questions:
        answer = q["answer_aliases"][0]
        lines.append(
            {
                "text": (
                    f"This passage concerns {q['question'].rstrip('?').lower()}. "
                    f"The established answer is {answer}, as reported across the {q['domain']} literature."
                ),
                "source_url": f"https://synthetic.example/{q['id']}",
                "title": f"Synthetic passage {q['id']}",
            }
        )
        # Same-domain distractor with no answer string.
        lines.append(
            {
                "text": (
                    f"A general discussion of {q['domain']} research methodology and reporting standards, "
                    f"touching on {q['question'].rstrip('?').lower()} without stating any specific result."
                ),
                "source_url": f"https://synthetic.example/{q['id']}-distractor",
                "title": f"Distractor {q['id']}",
            }
        )

    path = tmp_path / "corpus.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in lines), encoding="utf-8")

    monkeypatch.setenv("RETRIEVAL_PREFETCH_K", "10")
    get_settings.cache_clear()
    embedder = _FakeEmbedder()
    monkeypatch.setattr("app.rag.embedder.get_embedder", lambda: embedder)
    monkeypatch.setattr("app.rag.ingestion.get_embedder", lambda: embedder)
    monkeypatch.setattr("app.rag.retriever.get_embedder", lambda: embedder)

    async def _reranker():
        return _FakeReranker()

    monkeypatch.setattr("app.rag.retriever.get_reranker", _reranker)
    init_qdrant_client(get_settings(), location=":memory:")
    try:
        yield path
    finally:
        await close_qdrant_client()


async def test_eval_harness_produces_comparable_configurations(synthetic_corpus) -> None:
    report = await run_retrieval_eval(
        limit=N_QUESTIONS, corpus_file=synthetic_corpus, rebuild=True, collection=COLLECTION
    )

    assert report["questions"] == N_QUESTIONS
    assert report["corpus"]["chunks"] >= N_QUESTIONS * 2
    labels = [c["label"] for c in report["configurations"]]
    assert labels == ["bm25", "dense", "hybrid", "hybrid+rerank"]

    for config in report["configurations"]:
        assert config["questions"] == N_QUESTIONS
        assert 0.0 <= config["recall@1"] <= config["recall@5"] <= config["recall@10"] <= 1.0
        assert 0.0 <= config["mrr@10"] <= 1.0
        assert config["mean_latency_ms"] >= 0
        assert len(config["per_question"]) == N_QUESTIONS

    # Every answer is in the corpus, so a working pipeline finds most of them.
    hybrid = next(c for c in report["configurations"] if c["label"] == "hybrid")
    assert hybrid["recall@5"] >= 0.5, "synthetic answers should be easy to retrieve"


async def test_headline_reports_the_rerank_delta(synthetic_corpus) -> None:
    report = await run_retrieval_eval(
        limit=N_QUESTIONS, corpus_file=synthetic_corpus, rebuild=True, collection=COLLECTION
    )
    head = report["headline"]
    before = next(c for c in report["configurations"] if c["label"] == "hybrid")["recall@5"]
    after = next(c for c in report["configurations"] if c["label"] == "hybrid+rerank")["recall@5"]
    assert head["recall@5_before_rerank"] == before
    assert head["recall@5_after_rerank"] == after
    assert head["delta"] == pytest.approx(after - before, abs=1e-6)
    assert report["labelling"].startswith("answer-in-passage")


async def test_corpus_is_reused_unless_rebuild_is_requested(synthetic_corpus) -> None:
    first = await run_retrieval_eval(
        limit=2,
        corpus_file=synthetic_corpus,
        rebuild=True,
        collection=COLLECTION,
        configurations=[("hybrid", "hybrid", False)],
    )
    second = await run_retrieval_eval(
        limit=2,
        corpus_file=synthetic_corpus,
        rebuild=False,
        collection=COLLECTION,
        configurations=[("hybrid", "hybrid", False)],
    )
    assert first["corpus"]["source"].startswith("file:")
    assert second["corpus"]["source"] == "existing"
    assert second["corpus"]["chunks"] == first["corpus"]["chunks"]


def test_table_renders() -> None:
    from eval.retrieval import format_table

    report = {
        "questions": 50,
        "labelling": "answer-in-passage (alias string match)",
        "corpus": {"chunks": 900, "source": "web"},
        "configurations": [
            {
                "label": "hybrid",
                "recall@1": 0.4,
                "recall@5": 0.7,
                "recall@10": 0.8,
                "mrr@10": 0.52,
                "mean_latency_ms": 60.0,
            },
            {
                "label": "hybrid+rerank",
                "recall@1": 0.6,
                "recall@5": 0.82,
                "recall@10": 0.86,
                "mrr@10": 0.68,
                "mean_latency_ms": 180.0,
            },
        ],
        "headline": {
            "recall@5_before_rerank": 0.7,
            "recall@5_after_rerank": 0.82,
            "delta": 0.12,
            "rerank_latency_cost_ms": 120.0,
        },
    }
    table = format_table(report)
    assert "hybrid+rerank" in table
    assert "0.70 → 0.82" in table
    assert "+120ms per query" in table


async def test_sparse_only_run_needs_no_embedder(synthetic_corpus, monkeypatch: pytest.MonkeyPatch) -> None:
    """A BM25-only evaluation must not require the embedding model."""

    def _no_embedder():  # noqa: ANN202
        raise RuntimeError("Embedder has not been initialised.")

    monkeypatch.setattr("app.rag.embedder.get_embedder", _no_embedder)
    report = await run_retrieval_eval(
        limit=3, corpus_file=synthetic_corpus, rebuild=False, collection=COLLECTION,
        configurations=[("bm25", "sparse", False)],
    )
    assert report["configurations"][0]["label"] == "bm25"
    assert report["configurations"][0]["questions"] == 3
