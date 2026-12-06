"""
Research API router.

Endpoints
---------
POST /research/start        — kick off a new research session
GET  /research/{session_id} — poll session status
GET  /reports/{report_id}   — retrieve the full report
GET  /research/{session_id}/usage — tokens, $ and seconds per agent for a run
GET  /reports/{report_id}   — retrieve the full report
POST /reports/{report_id}/ask — follow-up question answered from the report + its sources
POST /memory/ask            — question answered from the whole knowledge base
GET  /memory/search         — raw hybrid retrieval (debugging / MCP)
GET  /history               — list past sessions (paginated)
DELETE /history/{session_id} — delete a session and its report
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.postgres.session import get_db as get_db_session
from app.features.research import schemas, service
from app.graph.workflow import ResearchWorkflow

logger = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------


def get_workflow(request: Request) -> ResearchWorkflow:
    """Pull the ResearchWorkflow singleton from app.state."""
    workflow: ResearchWorkflow = request.app.state.workflow
    return workflow


DbSession = Annotated[AsyncSession, Depends(get_db_session)]
Workflow = Annotated[ResearchWorkflow, Depends(get_workflow)]


# ---------------------------------------------------------------------------
# Research endpoints
# ---------------------------------------------------------------------------


@router.post(
    "/research/start",
    response_model=schemas.ResearchSessionResponse,
    status_code=202,
    summary="Start a new research session",
)
async def start_research(
    body: schemas.StartResearchRequest,
    workflow: Workflow,
    db: DbSession,
) -> schemas.ResearchSessionResponse:
    """Create a research session and run the multi-agent pipeline.

    Blocks until the pipeline completes (or fails) then returns the session
    record.  The ``report_id`` field is populated on success.
    """
    db_session = await service.create_session_row(query=body.query, db=db)
    asyncio.create_task(
        service.run_workflow_background(
            session_id=db_session.id,
            query=body.query,
            workflow=workflow,
            mode=body.mode,
        )
    )
    return schemas.ResearchSessionResponse(
        session_id=db_session.id,
        query=db_session.query,
        status=db_session.status,
        report_id=None,
        created_at=db_session.created_at,
        completed_at=db_session.completed_at,
    )


@router.get(
    "/research/{session_id}",
    response_model=schemas.ResearchSessionResponse,
    summary="Get research session status",
)
async def get_research_session(
    session_id: uuid.UUID,
    db: DbSession,
) -> schemas.ResearchSessionResponse:
    """Return status and report_id for a research session."""
    db_session = await service.get_session(session_id, db)
    if db_session is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    report_id = db_session.report.id if db_session.report else None
    error_msg = (db_session.metadata_ or {}).get("error") if db_session.status == "failed" else None
    return schemas.ResearchSessionResponse(
        session_id=db_session.id,
        query=db_session.query,
        status=db_session.status,
        report_id=report_id,
        error=error_msg,
        created_at=db_session.created_at,
        completed_at=db_session.completed_at,
    )


# ---------------------------------------------------------------------------
# Report endpoints
# ---------------------------------------------------------------------------


@router.get(
    "/reports/{report_id}",
    response_model=schemas.ReportResponse,
    summary="Get a completed research report",
)
async def get_report(
    report_id: uuid.UUID,
    db: DbSession,
) -> schemas.ReportResponse:
    """Return the full report including all sections and citations."""
    db_report = await service.get_report(report_id, db)
    if db_report is None:
        raise HTTPException(status_code=404, detail="Report not found.")

    phd_data = db_report.content.get("phd_annotations")
    phd_annotations = schemas.PhDAnnotationsResponse(**phd_data) if phd_data else None

    content = schemas.ReportContentResponse(
        body_sections=[
            schemas.BodySectionResponse(**s)
            for s in db_report.content.get("body_sections", [])
        ],
        synthesis=db_report.content.get("synthesis", ""),
        conclusion=db_report.content.get("conclusion", ""),
        phd_annotations=phd_annotations,
    )

    session_meta = (db_report.session.metadata_ or {}) if db_report.session else {}
    return schemas.ReportResponse(
        citation_check=db_report.content.get("citation_check"),
        usage=session_meta.get("usage"),
        id=db_report.id,
        session_id=db_report.session_id,
        title=db_report.title,
        introduction=db_report.executive_summary,
        content=content,
        word_count=db_report.word_count,
        quality_score=db_report.quality_score,
        citations=[
            schemas.CitationResponse(
                number=c.citation_number,
                source_url=c.source_url,
                source_type=c.source_type,
            )
            for c in db_report.citations
        ],
        created_at=db_report.created_at,
    )


@router.get(
    "/research/{session_id}/usage",
    response_model=schemas.SessionUsageResponse,
    summary="Cost, latency, model routing and context stats for a research run",
)
async def get_session_usage(session_id: uuid.UUID, db: DbSession) -> schemas.SessionUsageResponse:
    db_session = await service.get_session(session_id, db)
    if db_session is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return schemas.SessionUsageResponse(
        session_id=db_session.id, status=db_session.status, metadata=db_session.metadata_ or {}
    )


# ---------------------------------------------------------------------------
# Memory / follow-up endpoints
# ---------------------------------------------------------------------------


def _knowledge_base_unavailable(exc: Exception) -> HTTPException:
    """Map a retrieval/embedder failure to 503 rather than a bare 500.

    These endpoints depend on Qdrant and the embedding model, which the health
    endpoint reports on separately; a clear 503 tells the caller to check those
    rather than suspect their question.
    """
    logger.warning("Knowledge base query failed.", extra={"error": str(exc)})
    return HTTPException(
        status_code=503,
        detail=(
            "The knowledge base is unavailable (vector store or embedding model "
            f"not ready): {exc}"
        ),
    )


def _answer_response(answer: Any) -> schemas.AnswerResponse:
    return schemas.AnswerResponse(
        question=answer.question,
        answer=answer.answer,
        sources=[schemas.AnswerSource(**s) for s in answer.sources],
        model=answer.model,
        prompt_version=answer.prompt_version,
    )


@router.post(
    "/reports/{report_id}/ask",
    response_model=schemas.AnswerResponse,
    summary="Ask a follow-up question about a report",
)
async def ask_report(
    report_id: uuid.UUID, body: schemas.AskRequest, db: DbSession
) -> schemas.AnswerResponse:
    """Answered from the report's own sections plus the sources it cited."""
    from app.rag.memory import answer_question  # noqa: PLC0415

    db_report = await service.get_report(report_id, db)
    if db_report is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    try:
        answer = await answer_question(
            body.question,
            session_id=str(db_report.session_id),
            source_urls=[c.source_url for c in db_report.citations],
            k=body.k,
        )
    except Exception as exc:
        raise _knowledge_base_unavailable(exc) from exc
    return _answer_response(answer)


@router.post(
    "/memory/ask",
    response_model=schemas.AnswerResponse,
    summary="Ask a question across every past report and source",
)
async def ask_memory(body: schemas.AskRequest) -> schemas.AnswerResponse:
    from app.rag.memory import answer_question  # noqa: PLC0415

    try:
        answer = await answer_question(body.question, k=body.k)
    except Exception as exc:
        raise _knowledge_base_unavailable(exc) from exc
    return _answer_response(answer)


@router.get(
    "/memory/search",
    response_model=schemas.MemorySearchResponse,
    summary="Hybrid search over the knowledge base",
)
async def search_memory(
    q: str = Query(min_length=2, max_length=500),
    k: int = Query(default=8, ge=1, le=30),
    mode: str = Query(default="hybrid", pattern="^(dense|sparse|hybrid)$"),
    rerank: bool = Query(default=True),
) -> schemas.MemorySearchResponse:
    from app.rag import retrieve  # noqa: PLC0415
    from app.rag.schemas import RetrievalQuery  # noqa: PLC0415

    try:
        hits = await retrieve(RetrievalQuery(text=q, k=k, mode=mode, rerank=rerank))
    except Exception as exc:
        raise _knowledge_base_unavailable(exc) from exc
    return schemas.MemorySearchResponse(
        query=q,
        mode=mode,
        reranked=rerank,
        hits=[
            schemas.MemoryHit(
                text=h.text, source_url=h.source_url, title=h.title, doc_type=h.doc_type,
                score=h.score, rerank_score=h.rerank_score,
            )
            for h in hits
        ],
    )


# ---------------------------------------------------------------------------
# History endpoints
# ---------------------------------------------------------------------------


@router.get(
    "/history",
    response_model=schemas.HistoryResponse,
    summary="List research history",
)
async def list_history(
    db: DbSession,
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=20, ge=1, le=100),
) -> schemas.HistoryResponse:
    """Return a paginated list of past research sessions."""
    sessions, total = await service.list_sessions(db, page=page, limit=limit)
    items = [
        schemas.HistoryItemResponse(
            session_id=s.id,
            query=s.query,
            status=s.status,
            report_id=s.report.id if s.report else None,
            created_at=s.created_at,
            completed_at=s.completed_at,
        )
        for s in sessions
    ]
    return schemas.HistoryResponse(
        items=items,
        total=total,
        page=page,
        limit=limit,
    )


@router.delete(
    "/history/{session_id}",
    status_code=204,
    summary="Delete a research session",
)
async def delete_session(
    session_id: uuid.UUID,
    db: DbSession,
) -> None:
    """Delete a session, its report and citations (cascade) and the report's memory chunks.

    Web sources fetched by the session stay in memory — they are shared
    knowledge, not part of the user's report.
    """
    db_session = await service.get_session(session_id, db)
    if db_session is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    await db.delete(db_session)
    await db.commit()
    await service.forget_report_memory(str(session_id))
