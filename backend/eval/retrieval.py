"""
Retrieval evaluation: BM25 vs dense vs hybrid, before and after reranking.

Test set
--------
``eval/datasets/retrieval_qa.json`` — 50 questions across 6 domains, each with
the known answer written as a list of aliases.

Relevance labelling (answer-in-passage)
---------------------------------------
A retrieved passage counts as relevant when it contains one of the question's
answer aliases, after lower-casing and whitespace/hyphen normalisation.  This
is the standard open-domain QA proxy (DPR, Natural Questions): it needs no
hand-labelled corpus, so the same 50 questions can be measured against any
corpus — including one built from the live web.

It is a proxy, with two known biases, both reported with the results:
- a passage can contain the answer string without answering the question
  (false positive), and
- a passage can answer it in other words (false negative).
Both affect every configuration equally, so comparisons between
configurations stay fair even where the absolute number is approximate.

Corpus
------
``build_corpus`` ingests into a separate Qdrant collection (default
``litreviewer_eval``), leaving the production knowledge base untouched.  An
existing collection is reused unless ``--rebuild``.

Two corpus modes, because the choice decides what the metrics can show:

``questions`` — one search per question. Every answer-bearing passage is then
    almost certainly in anyone's top 5, so recall@5 saturates near 1.0 for
    every configuration and cannot discriminate between them. Useful only as
    a smoke test.
``topics`` (default) — searches the question's *topic* rather than the
    question, and adds distractor documents from unrelated domains. The
    answer is no longer guaranteed to be retrievable, so recall has room to
    move and reranking has something to fix.

``--corpus-file`` ingests a local JSONL corpus instead
(``{"text", "source_url", "title"}`` per line) for offline runs.

Metrics per configuration: recall@1/5/10, MRR@10, mean latency.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings
from app.db.qdrant.client import ensure_collection_exists, get_qdrant_client
from app.rag.ingestion import ingest_documents
from app.rag.retriever import retrieve
from app.rag.schemas import DocumentInput, RetrievalQuery
from app.tools.web_search import web_search

logger = logging.getLogger(__name__)

DATASET_PATH = Path(__file__).parent / "datasets" / "retrieval_qa.json"

# Broad searches whose results are plausible-looking academic text for a
# *different* question. These are what make the ranking task non-trivial:
# without them, almost any retriever puts the answer in the top 5.
DISTRACTOR_QUERIES = [
    "machine learning model evaluation methodology survey",
    "experimental reproducibility in computational research",
    "statistical significance testing in empirical studies",
    "research funding trends and institutional collaboration",
    "peer review process and publication bias analysis",
    "open access preprint repositories adoption",
    "laboratory instrumentation calibration standards",
    "science communication and public understanding",
    "interdisciplinary research team dynamics",
    "graduate training and doctoral supervision practices",
]
EVAL_COLLECTION = "litreviewer_eval"
EVAL_SESSION = "eval-retrieval"

# (label, mode, rerank) — the configurations compared.
CONFIGURATIONS: list[tuple[str, str, bool]] = [
    ("bm25", "sparse", False),
    ("dense", "dense", False),
    ("hybrid", "hybrid", False),
    ("hybrid+rerank", "hybrid", True),
]
K_VALUES = (1, 5, 10)
_MAX_K = max(K_VALUES)


def load_questions(limit: int | None = None) -> list[dict[str, Any]]:
    with DATASET_PATH.open(encoding="utf-8") as f:
        rows = json.load(f)
    return rows[:limit] if limit else rows


# ---------------------------------------------------------------------------
# Relevance labelling
# ---------------------------------------------------------------------------


_QUESTION_PREFIX = re.compile(
    r"^(which|what|who|how|why|when|where)\b[^a-z0-9]*", re.I
)
_STOP_PHRASES = (
    "is used", "are used", "is the", "are the", "does", "do ", "did ", "was ", "were ",
)


def _topic_query(question: dict[str, Any]) -> str:
    """Turn a question into a topic search that does not contain its answer.

    "Which quantum error-correcting code on a two-dimensional qubit lattice is
    the leading route to fault tolerance?" becomes a domain-flavoured topic
    search, so whether the answer passage is retrievable is what the metric
    measures rather than something the corpus build guarantees.
    """
    text = _QUESTION_PREFIX.sub("", question["question"].rstrip("?")).strip()
    for phrase in _STOP_PHRASES:
        text = text.replace(phrase, " ")
    words = [w for w in re.split(r"\s+", text) if len(w) > 2][:8]
    return f"{' '.join(words)} {question['domain'].replace('_', ' ')} research"


def _normalise(text: str) -> str:
    return re.sub(r"[\s\-_]+", " ", text.lower())


# Suffixes an answer may carry in running text ("quadratic" → "quadratically",
# "entangle" → "entanglement").  Deliberately a closed list: allowing any
# suffix would match "rag" inside "ragged".
_INFLECTIONS = r"(?:s|es|ed|d|ing|ly|ally|ical|ically|ation|ations|ment|ments)?"


def is_relevant(passage: str, aliases: list[str]) -> bool:
    """True when the passage contains an answer alias as a whole word/phrase.

    The alias must start at a word boundary and may carry a common inflection.
    """
    haystack = _normalise(passage)
    for alias in aliases:
        needle = re.escape(_normalise(alias))
        if re.search(rf"(?<![a-z0-9]){needle}{_INFLECTIONS}(?![a-z0-9])", haystack):
            return True
    return False


# ---------------------------------------------------------------------------
# Corpus construction
# ---------------------------------------------------------------------------


async def _collection_size(collection: str) -> int:
    try:
        return (await get_qdrant_client().count(collection_name=collection, exact=True)).count
    except Exception:
        return 0


async def build_corpus(
    questions: list[dict[str, Any]],
    *,
    settings: Settings,
    collection: str = EVAL_COLLECTION,
    corpus_file: Path | None = None,
    rebuild: bool = False,
    results_per_question: int = 10,
    mode: str = "topics",
) -> dict[str, Any]:
    """Ensure the eval collection holds a corpus; return build stats."""
    client = get_qdrant_client()
    if rebuild:
        try:
            await client.delete_collection(collection_name=collection)
        except Exception as exc:
            logger.debug("No existing eval collection to delete: %s", exc)
    await ensure_collection_exists(settings, collection)

    existing = await _collection_size(collection)
    if existing and not rebuild:
        logger.info("Eval corpus: reusing %d existing chunks in %s.", existing, collection)
        return {"source": "existing", "chunks": existing, "documents": 0}

    if corpus_file is not None:
        docs = [
            DocumentInput(
                text=row["text"],
                source_url=row.get("source_url", f"file://{corpus_file.name}#{i}"),
                doc_type="web",
                title=row.get("title", ""),
            )
            for i, row in enumerate(
                json.loads(line)
                for line in corpus_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        ]
        source = f"file:{corpus_file.name}"
    else:
        if mode == "questions":
            queries = [q["question"] for q in questions]
        else:
            # Topic searches: the answer is not handed to the retriever.
            queries = [_topic_query(q) for q in questions] + DISTRACTOR_QUERIES
        logger.info("Eval corpus: fetching web sources (mode=%s, %d queries).", mode, len(queries))
        batches = await asyncio.gather(
            *[web_search(q, settings=settings, max_results=results_per_question) for q in queries]
        )
        docs = [
            DocumentInput(text=hit.content, source_url=hit.url, doc_type="web", title=hit.title)
            for batch in batches
            for hit in batch
            if hit.content and hit.url
        ]
        source = f"web:{mode}"

    # Deduplicate by URL so one page is ingested once.
    unique: dict[str, DocumentInput] = {}
    for doc in docs:
        unique.setdefault(doc.source_url, doc)
    summary = await ingest_documents(
        list(unique.values()), EVAL_SESSION, settings=settings, collection_name=collection
    )
    total = await _collection_size(collection)
    logger.info(
        "Eval corpus: %d documents → %d chunks (%d total).",
        summary.total,
        summary.total_chunks,
        total,
    )
    return {"source": source, "documents": summary.total, "chunks": total}


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


@dataclass
class ConfigMetrics:
    label: str
    mode: str
    rerank: bool
    questions: int = 0
    hits_at: dict[int, int] = field(default_factory=dict)
    reciprocal_ranks: list[float] = field(default_factory=list)
    latencies: list[float] = field(default_factory=list)
    per_question: list[dict[str, Any]] = field(default_factory=list)

    def recall_at(self, k: int) -> float:
        return round(self.hits_at.get(k, 0) / self.questions, 4) if self.questions else 0.0

    @property
    def mrr(self) -> float:
        return (
            round(sum(self.reciprocal_ranks) / len(self.reciprocal_ranks), 4)
            if self.reciprocal_ranks
            else 0.0
        )

    @property
    def mean_latency_ms(self) -> float:
        return round(1000 * sum(self.latencies) / len(self.latencies), 1) if self.latencies else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "mode": self.mode,
            "rerank": self.rerank,
            "questions": self.questions,
            **{f"recall@{k}": self.recall_at(k) for k in K_VALUES},
            "mrr@10": self.mrr,
            "mean_latency_ms": self.mean_latency_ms,
            "per_question": self.per_question,
        }


async def measure_configuration(
    questions: list[dict[str, Any]],
    label: str,
    mode: str,
    rerank: bool,
    *,
    collection: str = EVAL_COLLECTION,
) -> ConfigMetrics:
    metrics = ConfigMetrics(label=label, mode=mode, rerank=rerank, questions=len(questions))

    # Warm-up: the first query of a run pays for a cold index and an uncached
    # query embedding. Without this, whichever config runs first absorbs the
    # cold cost and every later config looks artificially fast.
    if questions:
        await retrieve(
            RetrievalQuery(
                text=questions[0]["question"], k=_MAX_K, mode=mode, rerank=rerank, doc_types=["web"]
            ),
            collection_name=collection,
        )

    for q in questions:
        start = time.monotonic()
        hits = await retrieve(
            RetrievalQuery(
                text=q["question"], k=_MAX_K, mode=mode, rerank=rerank, doc_types=["web"]
            ),
            collection_name=collection,
        )
        metrics.latencies.append(time.monotonic() - start)

        ranks = [i for i, h in enumerate(hits, start=1) if is_relevant(h.text, q["answer_aliases"])]
        first = ranks[0] if ranks else None
        for k in K_VALUES:
            if first is not None and first <= k:
                metrics.hits_at[k] = metrics.hits_at.get(k, 0) + 1
        metrics.reciprocal_ranks.append(1.0 / first if first else 0.0)
        metrics.per_question.append(
            {
                "id": q["id"],
                "domain": q["domain"],
                "first_relevant_rank": first,
                "relevant_in_top10": len(ranks),
                "retrieved": len(hits),
                "top_source": hits[0].source_url if hits else "",
            }
        )

    logger.info(
        "Eval[%s]: recall@5=%.2f mrr=%.2f latency=%.0fms",
        label,
        metrics.recall_at(5),
        metrics.mrr,
        metrics.mean_latency_ms,
    )
    return metrics


async def run_retrieval_eval(
    *,
    limit: int | None = None,
    corpus_file: Path | None = None,
    rebuild: bool = False,
    collection: str = EVAL_COLLECTION,
    configurations: list[tuple[str, str, bool]] | None = None,
    corpus_mode: str = "topics",
) -> dict[str, Any]:
    """Build (or reuse) the corpus and measure every retrieval configuration."""
    settings = get_settings()
    questions = load_questions(limit)
    corpus = await build_corpus(
        questions,
        settings=settings,
        collection=collection,
        corpus_file=corpus_file,
        rebuild=rebuild,
        mode=corpus_mode,
    )

    # Pre-embed every question before measuring anything. Query embeddings are
    # cached, so without this the first config to need a dense vector pays for
    # all 50 embeddings and every later config reads them from cache — which
    # made dense look 20x slower than hybrid when they do the same work.
    # Only needed when a config uses dense vectors, and never fatal: a
    # sparse-only run requires no embedder at all.
    configs = configurations or CONFIGURATIONS
    if any(mode != "sparse" for _, mode, _ in configs):
        try:
            from app.rag.embedder import get_embedder  # noqa: PLC0415

            embedder = get_embedder()
            for q in questions:
                await embedder.embed_query(q["question"])
        except Exception as exc:
            logger.warning("Could not pre-warm query embeddings (latency may be skewed): %s", exc)

    results = []
    for label, mode, rerank in configs:
        results.append(
            (
                await measure_configuration(questions, label, mode, rerank, collection=collection)
            ).to_dict()
        )

    baseline = next((r for r in results if r["label"] == "hybrid"), results[0])
    reranked = next((r for r in results if r["label"] == "hybrid+rerank"), None)
    return {
        "dataset": str(DATASET_PATH.name),
        "questions": len(questions),
        "corpus": corpus,
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model,
        "labelling": "answer-in-passage (alias string match)",
        "measurement_notes": [
            "Each config is warmed up with one query before timing, so latency is measured warm.",
            "All query embeddings are computed before measurement, so every config is timed with a warm embedding cache and latency reflects retrieval only.",
            "Reranking latency is CPU-bound cross-encoder inference over retrieval_prefetch_k candidates.",
            "The answer-in-passage label is a string match, which structurally favours BM25 — it rewards the same lexical overlap BM25 ranks on.",
        ],
        "configurations": results,
        "headline": {
            "recall@5_before_rerank": baseline["recall@5"],
            "recall@5_after_rerank": reranked["recall@5"] if reranked else None,
            "delta": round(reranked["recall@5"] - baseline["recall@5"], 4) if reranked else None,
            "rerank_latency_cost_ms": round(
                reranked["mean_latency_ms"] - baseline["mean_latency_ms"], 1
            )
            if reranked
            else None,
        },
    }


def format_table(report: dict[str, Any]) -> str:
    header = f"{'config':<16}{'recall@1':>10}{'recall@5':>10}{'recall@10':>11}{'MRR@10':>9}{'latency':>11}"
    lines = [header, "-" * len(header)]
    for row in report["configurations"]:
        lines.append(
            f"{row['label']:<16}{row['recall@1']:>10.2f}{row['recall@5']:>10.2f}"
            f"{row['recall@10']:>11.2f}{row['mrr@10']:>9.2f}{row['mean_latency_ms']:>9.0f}ms"
        )
    head = report["headline"]
    lines += [
        "",
        f"Corpus: {report['corpus']['chunks']} chunks from {report['corpus']['source']}; "
        f"{report['questions']} questions; labelling = {report['labelling']}.",
    ]
    if head["recall@5_after_rerank"] is not None:
        lines.append(
            f"recall@5 {head['recall@5_before_rerank']:.2f} → {head['recall@5_after_rerank']:.2f} "
            f"({head['delta']:+.2f}) after reranking, +{head['rerank_latency_cost_ms']:.0f}ms per query."
        )
    return "\n".join(lines)
