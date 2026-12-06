"""
Long-term memory: every fetched source and every finished report is stored in
Qdrant, and the research agent checks memory before going to the web.

Write path
----------
- ``remember_web_results``  — after each web search, the sanitised result
  snippets are chunked, embedded (dense + BM25) and upserted as
  ``doc_type="web"``.  Runs as a background task so search latency is not
  affected; IDs are content-addressed so re-fetching a page is a no-op.
- ``remember_report``       — when a report is finished, each section is
  stored as ``doc_type="report"`` with ``source_url=report://<session>#<n>``.

Read path
---------
- ``recall``          — hybrid + reranked search over web sources and past
  reports; returns hits plus a ``covered`` flag that tells the caller whether
  memory alone is enough for that query (skip the web search).
- ``answer_question`` — follow-up Q&A over one report (its sections and cited
  sources) or over the whole knowledge base, answered by the ``qa`` role with
  [n] citations to the retrieved passages.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from app.config import get_settings
from app.rag.ingestion import ingest_documents
from app.rag.retriever import retrieve
from app.rag.schemas import DocumentInput, RetrievalQuery, RetrievalResult

logger = logging.getLogger(__name__)

MEMORY_DOC_TYPES = ["web", "report"]

_background: set[asyncio.Task[Any]] = set()


# ---------------------------------------------------------------------------
# Write path
# ---------------------------------------------------------------------------


async def remember_web_results(results: list[dict[str, Any]], session_id: str) -> int:
    """Store web results (dicts with text/source_url/title/query_used). Returns chunks written."""
    if not get_settings().memory_enabled or not results:
        return 0
    docs = [
        DocumentInput(
            text=str(r.get("text", "")),
            source_url=str(r.get("source_url", "")),
            doc_type="web",
            title=str(r.get("title", "")),
            extra_payload={"query": str(r.get("query_used", ""))},
        )
        for r in results
        if r.get("text") and r.get("source_url")
    ]
    summary = await ingest_documents(docs, session_id)
    return summary.total_chunks


def remember_web_results_background(results: list[dict[str, Any]], session_id: str) -> None:
    """Fire-and-forget ingestion; failures are logged, never raised."""
    if not get_settings().memory_enabled or not results:
        return

    async def _run() -> None:
        try:
            n = await remember_web_results(results, session_id)
            logger.info(
                "Memory: stored web results.", extra={"session_id": session_id, "chunks": n}
            )
        except Exception as exc:
            logger.warning("Memory: web-result ingestion failed.", extra={"error": str(exc)})

    task = asyncio.create_task(_run())
    _background.add(task)
    task.add_done_callback(_background.discard)


async def drain_background_tasks() -> None:
    """Wait for pending memory writes (used at shutdown and by eval scripts)."""
    if _background:
        await asyncio.gather(*list(_background), return_exceptions=True)


def remember_report_background(session_id: str, query: str, report: dict[str, Any]) -> None:
    """Fire-and-forget report ingestion.

    Embedding a finished report takes seconds to minutes on CPU. Awaiting it
    would hold the workflow open, so the API keeps reporting the session as
    "running" and the user cannot see a report that is already written.
    Failures are logged, never raised; ``drain_background_tasks`` flushes
    pending writes at shutdown.
    """
    if not get_settings().memory_enabled:
        return

    async def _run() -> None:
        try:
            await remember_report(session_id, query, report)
        except Exception as exc:
            logger.warning("Memory: report ingestion failed.", extra={"error": str(exc)})

    task = asyncio.create_task(_run())
    _background.add(task)
    task.add_done_callback(_background.discard)


async def remember_report(session_id: str, query: str, report: dict[str, Any]) -> int:
    """Store each section of a finished report as searchable memory."""
    if not get_settings().memory_enabled:
        return 0
    title = str(report.get("title", ""))
    sections: list[tuple[str, str]] = [("Introduction", str(report.get("introduction", "")))]
    sections += [(s.get("heading", ""), s.get("body", "")) for s in report.get("body_sections", [])]
    sections += [
        ("Synthesis", str(report.get("synthesis", ""))),
        ("Conclusion", str(report.get("conclusion", ""))),
    ]
    for key, value in (report.get("phd_annotations") or {}).items():
        sections.append((key.replace("_", " ").title(), str(value)))

    docs = [
        DocumentInput(
            text=f"{heading}\n\n{body}",
            source_url=f"report://{session_id}#{i}",
            doc_type="report",
            title=f"{title} — {heading}",
            extra_payload={"query": query, "report_title": title},
        )
        for i, (heading, body) in enumerate(sections)
        if body.strip()
    ]
    summary = await ingest_documents(docs, session_id)
    logger.info(
        "Memory: stored report.", extra={"session_id": session_id, "chunks": summary.total_chunks}
    )
    return summary.total_chunks


# ---------------------------------------------------------------------------
# Read path
# ---------------------------------------------------------------------------


@dataclass
class RecallResult:
    query: str
    hits: list[RetrievalResult] = field(default_factory=list)
    strong_hits: int = 0
    covered: bool = False


async def recall(
    query: str, k: int | None = None, doc_types: list[str] | None = None
) -> RecallResult:
    """Search memory; ``covered`` is True when memory alone answers ``query`` well.

    The research agent recalls only ``web`` sources by default: a past report is
    AI-written, so citing it as evidence in a new report would launder
    unverified claims.  Reports are searchable through ``answer_question``.
    """
    settings = get_settings()
    if not settings.memory_enabled:
        return RecallResult(query=query)
    hits = await retrieve(
        RetrievalQuery(text=query, k=k or settings.rag_top_k, doc_types=doc_types or ["web"])
    )
    strong = sum(1 for h in hits if (h.rerank_score or 0.0) >= settings.memory_min_rerank_score)
    # Coverage needs calibrated scores, so it is only decided when the reranker ran.
    covered = settings.rerank_enabled and strong >= settings.memory_min_hits
    return RecallResult(query=query, hits=hits, strong_hits=strong, covered=covered)


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[dict[str, Any]]
    model: str
    prompt_version: str


async def answer_question(
    question: str,
    *,
    session_id: str | None = None,
    source_urls: list[str] | None = None,
    k: int = 6,
) -> Answer:
    """Answer a follow-up question from memory.

    With ``session_id`` the search is scoped to that report's sections plus the
    sources it cited (``source_urls``); without it, the whole knowledge base.
    """
    from app.agents.base import ainvoke_with_retry, message_text  # noqa: PLC0415
    from app.guardrails.citations import normalise_citation_markers  # noqa: PLC0415
    from app.guardrails.sanitize import wrap_untrusted  # noqa: PLC0415
    from app.llm.registry import get_model_for_role, resolve_spec  # noqa: PLC0415
    from app.prompts import get_prompt  # noqa: PLC0415

    hits = await retrieve(
        RetrievalQuery(
            text=question,
            k=k,
            session_id=session_id or "",
            source_urls=source_urls or None,
            doc_types=None if session_id else MEMORY_DOC_TYPES,
        )
    )
    prompt = get_prompt("qa/answer")
    spec = resolve_spec("qa")
    if not hits:
        return Answer(
            question, "The available sources do not answer this.", [], str(spec), prompt.ref
        )

    context = "\n\n".join(
        wrap_untrusted(h.text, h.source_url, i) for i, h in enumerate(hits, start=1)
    )
    response = await ainvoke_with_retry(
        get_model_for_role("qa"),
        [
            {"role": "system", "content": prompt.text},
            {"role": "human", "content": f"Context passages:\n{context}\n\nQuestion: {question}"},
        ],
    )
    # Normalise provider-specific citation markers so the [n] references match
    # the passages below and the UI can render them.
    text = normalise_citation_markers(message_text(response))
    used = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
    sources = [
        {
            "number": i,
            "source_url": h.source_url,
            "title": h.title,
            "doc_type": h.doc_type,
            "score": round(h.score, 4),
            "cited": i in used,
            "snippet": h.text[:300],
        }
        for i, h in enumerate(hits, start=1)
    ]
    return Answer(question, text, sources, str(spec), prompt.ref)
