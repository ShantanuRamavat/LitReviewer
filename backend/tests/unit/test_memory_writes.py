"""Memory write path: ingestion must never block the caller.

Regression test for a real failure seen in an end-to-end run: the workflow
awaited report ingestion, so the API kept reporting a finished session as
"running" for minutes while the report was embedded on CPU.
"""

from __future__ import annotations

import asyncio

import pytest

from app.rag import memory

REPORT = {
    "title": "A Review",
    "introduction": "Intro text.",
    "body_sections": [{"heading": "S1", "body": "Body one."}],
    "synthesis": "Synthesis text.",
    "conclusion": "Conclusion text.",
}

WEB_RESULTS = [
    {"text": "Some fetched page text.", "source_url": "https://a.example/1", "title": "T", "query_used": "q"},
]


def test_report_ingestion_returns_before_it_finishes(monkeypatch: pytest.MonkeyPatch) -> None:
    started = asyncio.Event()
    finished: list[str] = []

    async def _slow_remember(session_id, query, report):  # noqa: ANN001, ANN202
        started.set()
        await asyncio.sleep(0.05)
        finished.append(session_id)
        return 3

    monkeypatch.setattr(memory, "remember_report", _slow_remember)

    async def main() -> None:
        memory.remember_report_background("s1", "q", REPORT)
        # The scheduling call returned while ingestion is still pending.
        assert finished == []
        await asyncio.sleep(0)
        assert started.is_set(), "the task must actually be scheduled"
        await memory.drain_background_tasks()
        assert finished == ["s1"], "drain must flush pending writes"

    asyncio.run(main())


def test_report_ingestion_failure_is_swallowed(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _boom(session_id, query, report):  # noqa: ANN001, ANN202
        raise RuntimeError("qdrant down")

    monkeypatch.setattr(memory, "remember_report", _boom)

    async def main() -> None:
        memory.remember_report_background("s1", "q", REPORT)
        await memory.drain_background_tasks()  # must not raise

    asyncio.run(main())


def test_web_result_ingestion_failure_is_swallowed(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _boom(results, session_id):  # noqa: ANN001, ANN202
        raise RuntimeError("embedder unavailable")

    monkeypatch.setattr(memory, "remember_web_results", _boom)

    async def main() -> None:
        memory.remember_web_results_background(WEB_RESULTS, "s1")
        await memory.drain_background_tasks()

    asyncio.run(main())


def test_nothing_is_scheduled_when_memory_is_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.config import get_settings

    monkeypatch.setenv("MEMORY_ENABLED", "false")
    get_settings.cache_clear()

    async def _should_not_run(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("must not ingest when memory is disabled")

    monkeypatch.setattr(memory, "remember_report", _should_not_run)
    monkeypatch.setattr(memory, "remember_web_results", _should_not_run)

    async def main() -> None:
        memory.remember_report_background("s1", "q", REPORT)
        memory.remember_web_results_background(WEB_RESULTS, "s1")
        await memory.drain_background_tasks()

    asyncio.run(main())


def test_empty_web_results_schedule_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _should_not_run(results, session_id):  # noqa: ANN001, ANN202
        raise AssertionError("must not ingest an empty batch")

    monkeypatch.setattr(memory, "remember_web_results", _should_not_run)

    async def main() -> None:
        memory.remember_web_results_background([], "s1")
        await memory.drain_background_tasks()

    asyncio.run(main())


def test_workflow_does_not_await_report_ingestion() -> None:
    """The workflow schedules ingestion rather than awaiting it."""
    import inspect

    from app.graph import workflow

    source = inspect.getsource(workflow.ResearchWorkflow.run)
    assert "remember_report_background(" in source
    assert "await remember_report(" not in source
