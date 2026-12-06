"""
Orchestration-graph behaviour, with stub agents.

The four agents are replaced by stubs so the test exercises the wiring the
graph actually owns: the quality-gate loop, finding accumulation across
iterations, context compression between iterations, the research-failure
fallback, and the citation-check guardrail that runs after writing.
"""

from __future__ import annotations

from typing import Any

import pytest

from app.agents.critic.schemas import CriticOutput, CritiqueOutput
from app.agents.factchecker.schemas import FactCheckerOutput, VerifiedFinding
from app.agents.research.schemas import Finding, ResearchAgentOutput
from app.agents.writer.schemas import BodySection, Report, ReportCitation, WriterAgentOutput
from app.core.exceptions import AgentExecutionError
from app.graph.state import ResearchWorkflowState
from app.graph.workflow import _build_graph

SOURCE_TEXT = (
    "Self-attention has quadratic cost in the sequence length, which limits long contexts."
)


def _initial_state(**overrides: Any) -> ResearchWorkflowState:
    state: dict[str, Any] = {
        "query": "attention scaling",
        "session_id": "s1",
        "mode": "general",
        "iteration": 0,
        "critique_suggestions": [],
        "findings": [],
        "queries_executed": [],
        "total_rag_results": 0,
        "total_web_results": 0,
        "all_findings": [],
        "sources": {},
        "tool_trace": [],
        "prior_summary": "",
        "context_stats": [],
        "verified_findings": [],
        "factcheck_stats": {},
        "quality_score": 0.0,
        "critique": None,
        "report": None,
        "citations": [],
        "citation_check": None,
        "status": "researching",
        "error": None,
        "started_at": "2026-01-01T00:00:00Z",
        "completed_at": None,
    }
    state.update(overrides)
    return state  # type: ignore[return-value]


class StubResearch:
    """Returns a fresh finding per iteration; can be told to fail."""

    def __init__(self, fail_on: set[int] | None = None) -> None:
        self.fail_on = fail_on or set()
        self.calls: list[dict[str, Any]] = []

    async def run(self, query: str, session_id: str, **kwargs: Any) -> ResearchAgentOutput:
        iteration = kwargs.get("iteration", 0)
        self.calls.append({"iteration": iteration, **kwargs})
        if iteration in self.fail_on:
            raise AgentExecutionError(detail="search backend down")
        url = f"https://a.example/paper{iteration}"
        return ResearchAgentOutput(
            findings=[
                Finding(
                    text=f"Attention cost is quadratic (iteration {iteration}).",
                    source_url=url,
                    relevance_score=0.9,
                    source_type="web",
                    query_used=query,
                )
            ],
            queries_executed=[f"q{iteration}"],
            total_rag_results=1,
            total_web_results=2,
            iteration=iteration,
            sources={url: SOURCE_TEXT},
            tool_trace=[
                {"tool": "web_search", "query": f"q{iteration}", "hits": 2, "covered": False}
            ],
            gather_method="tool_calling",
        )


class StubFactChecker:
    def __init__(self, disputed: bool = False) -> None:
        self.disputed = disputed

    async def run(
        self, query: str, session_id: str, *, findings: list[dict[str, Any]], **kwargs: Any
    ) -> FactCheckerOutput:
        verified = [
            VerifiedFinding(
                **{
                    k: v
                    for k, v in f.items()
                    if k in {"text", "source_url", "relevance_score", "source_type", "query_used"}
                },
                verified=not self.disputed,
                confidence=0.2 if self.disputed else 0.9,
                verification_note="stub",
            )
            for f in findings
        ]
        return FactCheckerOutput(
            verified_findings=verified,
            total_input=len(findings),
            total_verified=0 if self.disputed else len(verified),
            total_uncertain=0,
            total_disputed=len(verified) if self.disputed else 0,
        )


class StubCritic:
    """Scores low until ``sufficient_from`` so the loop can be observed."""

    def __init__(self, sufficient_from: int = 0) -> None:
        self.sufficient_from = sufficient_from
        self.seen: list[dict[str, Any]] = []

    async def run(
        self,
        query: str,
        session_id: str,
        *,
        verified_findings: list[dict[str, Any]],
        iteration: int = 0,
        **kwargs: Any,
    ) -> CriticOutput:
        self.seen.append(
            {
                "iteration": iteration,
                "findings": len(verified_findings),
                "prior_summary": kwargs.get("prior_summary", ""),
            }
        )
        good = iteration >= self.sufficient_from
        critique = CritiqueOutput(
            quality_score=0.9 if good else 0.2,
            coverage_score=0.9 if good else 0.2,
            gaps=[] if good else ["long-context benchmarks"],
            strengths=["clear"],
            is_sufficient=good,
            suggestions=[] if good else ["long context benchmark results"],
        )
        return CriticOutput(
            critique=critique,
            quality_score=critique.quality_score,
            is_sufficient=good,
            suggestions=critique.suggestions,
        )


class StubWriter:
    def __init__(self) -> None:
        self.received: list[int] = []

    async def run(
        self, query: str, session_id: str, *, findings: list[dict[str, Any]], **kwargs: Any
    ) -> WriterAgentOutput:
        self.received.append(len(findings))
        citations = [
            ReportCitation(number=i + 1, source_url=f["source_url"], source_type="web")
            for i, f in enumerate(findings)
        ]
        return WriterAgentOutput(
            report=Report(
                title="Attention Scaling",
                introduction="Intro without citations.",
                body_sections=[
                    BodySection(
                        heading="Cost",
                        body="Attention cost is quadratic in sequence length [1].",
                        citation_numbers=[1],
                    ),
                    BodySection(
                        heading="Limits",
                        body="Attention is free and instant [1].",
                        citation_numbers=[1],
                    ),
                ],
                synthesis="Synthesis [1].",
                conclusion="Conclusion.",
            ),
            citations=citations,
            session_id=session_id,
        )


@pytest.fixture
def no_citation_check(monkeypatch: pytest.MonkeyPatch):
    from app.config import get_settings

    monkeypatch.setenv("CITATION_CHECK_ENABLED", "false")
    get_settings.cache_clear()
    yield


def _graph(research, factchecker, critic, writer):  # noqa: ANN001
    return _build_graph(research, factchecker, critic, writer).compile()


async def test_happy_path_reaches_complete(no_citation_check) -> None:
    writer = StubWriter()
    graph = _graph(StubResearch(), StubFactChecker(), StubCritic(sufficient_from=0), writer)
    final = await graph.ainvoke(_initial_state())

    assert final["status"] == "complete"
    assert final["report"]["title"] == "Attention Scaling"
    assert final["citations"] and final["completed_at"]
    assert final["iteration"] == 0
    assert writer.received == [1]
    assert final["factcheck_stats"]["total"] == 1


async def test_low_quality_loops_once_and_accumulates_findings(no_citation_check) -> None:
    research = StubResearch()
    critic = StubCritic(sufficient_from=1)
    writer = StubWriter()
    graph = _graph(research, StubFactChecker(), critic, writer)
    final = await graph.ainvoke(_initial_state())

    assert final["status"] == "complete"
    assert final["iteration"] == 1, "exactly one loop"
    assert [c["iteration"] for c in research.calls] == [0, 1]
    assert len(final["all_findings"]) == 2, "findings from both iterations are kept"
    assert writer.received == [2]
    assert len(final["sources"]) == 2
    assert len(final["queries_executed"]) == 2


async def test_loop_passes_gaps_and_compressed_summary_forward(no_citation_check) -> None:
    research = StubResearch()
    critic = StubCritic(sufficient_from=1)
    graph = _graph(research, StubFactChecker(), critic, StubWriter())
    final = await graph.ainvoke(_initial_state())

    second_call = research.calls[1]
    assert second_call["gap_hints"] == ["long context benchmark results"]
    assert second_call["prior_summary"], "earlier findings are summarised for the planner"
    assert final["prior_summary"]
    # The critic sees the compressed summary on the second pass, not raw text.
    assert critic.seen[1]["prior_summary"]
    stats = {(s["consumer"], s["iteration"]) for s in final["context_stats"]}
    assert ("planner", 1) in stats and ("critic", 1) in stats


async def test_compression_off_sends_all_findings_raw(
    monkeypatch: pytest.MonkeyPatch, no_citation_check
) -> None:
    from app.config import get_settings

    monkeypatch.setenv("CONTEXT_COMPRESSION", "off")
    get_settings.cache_clear()
    critic = StubCritic(sufficient_from=1)
    graph = _graph(StubResearch(), StubFactChecker(), critic, StubWriter())
    final = await graph.ainvoke(_initial_state())

    assert critic.seen[1]["findings"] == 2, "critic receives every finding when compression is off"
    assert all(s["method"] == "off" for s in final["context_stats"] if s["consumer"] == "critic")


async def test_research_failure_on_first_iteration_fails_the_run(no_citation_check) -> None:
    graph = _graph(StubResearch(fail_on={0}), StubFactChecker(), StubCritic(), StubWriter())
    final = await graph.ainvoke(_initial_state())

    assert final["status"] == "failed"
    assert "Research phase failed" in final["error"]
    assert final["report"] is None


async def test_research_failure_during_loop_still_writes_a_report(no_citation_check) -> None:
    research = StubResearch(fail_on={1})
    writer = StubWriter()
    graph = _graph(research, StubFactChecker(), StubCritic(sufficient_from=5), writer)
    final = await graph.ainvoke(_initial_state())

    assert final["status"] == "complete", "prior findings are enough to write"
    assert writer.received == [1]


async def test_disputed_findings_are_dropped_before_writing(
    monkeypatch: pytest.MonkeyPatch, no_citation_check
) -> None:
    from app.config import get_settings

    monkeypatch.setenv("DROP_DISPUTED_FINDINGS", "true")
    get_settings.cache_clear()
    writer = StubWriter()
    graph = _graph(StubResearch(), StubFactChecker(disputed=True), StubCritic(), writer)
    final = await graph.ainvoke(_initial_state())

    assert final["status"] == "complete"
    assert final["factcheck_stats"]["disputed"] == 1


async def test_factchecker_can_be_disabled(
    monkeypatch: pytest.MonkeyPatch, no_citation_check
) -> None:
    from app.config import get_settings

    monkeypatch.setenv("ENABLE_FACTCHECKER", "false")
    get_settings.cache_clear()

    class Boom:
        async def run(self, *a: Any, **k: Any) -> Any:
            raise AssertionError("fact-checker must not run when disabled")

    graph = _graph(StubResearch(), Boom(), StubCritic(), StubWriter())
    final = await graph.ainvoke(_initial_state())

    assert final["status"] == "complete"
    assert final["factcheck_stats"]["enabled"] == 0
    assert final["verified_findings"][0]["verification_note"] == "Fact-checking disabled."


async def test_citation_check_runs_after_writing(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.guardrails.citations as citations
    from app.config import get_settings

    monkeypatch.setenv("CITATION_CHECK_ENABLED", "true")
    monkeypatch.setenv("CITATION_GUARDRAIL_ACTION", "flag")
    get_settings.cache_clear()

    async def _judge(claims, number_to_text):  # noqa: ANN001
        return {
            c.id: ("supported" if "quadratic" in c.sentence else "unsupported", "stub", None)
            for c in claims
        }

    monkeypatch.setattr(citations, "_judge_llm", _judge)
    graph = _graph(StubResearch(), StubFactChecker(), StubCritic(), StubWriter())
    final = await graph.ainvoke(_initial_state())

    check = final["citation_check"]
    assert final["status"] == "complete"
    assert check["supported"] == 1 and check["unsupported"] == 2
    assert check["unsupported_rate"] == pytest.approx(2 / 3, abs=1e-4)  # reported rounded to 4 dp
    # flag mode leaves the text intact
    assert "Attention is free and instant [1]." in final["report"]["body_sections"][1]["body"]


async def test_remove_mode_strips_unsupported_sentences(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.guardrails.citations as citations
    from app.config import get_settings

    monkeypatch.setenv("CITATION_CHECK_ENABLED", "true")
    monkeypatch.setenv("CITATION_GUARDRAIL_ACTION", "remove")
    get_settings.cache_clear()

    async def _judge(claims, number_to_text):  # noqa: ANN001
        return {
            c.id: ("supported" if "quadratic" in c.sentence else "unsupported", "stub", None)
            for c in claims
        }

    monkeypatch.setattr(citations, "_judge_llm", _judge)
    graph = _graph(StubResearch(), StubFactChecker(), StubCritic(), StubWriter())
    final = await graph.ainvoke(_initial_state())

    bodies = [s["body"] for s in final["report"]["body_sections"]]
    assert "Attention is free and instant" not in " ".join(bodies)
    assert "quadratic in sequence length [1]." in bodies[0]
    assert final["citation_check"]["removed_sentences"] >= 1


async def test_citation_check_failure_does_not_lose_the_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.graph.nodes as graph_nodes
    from app.config import get_settings

    monkeypatch.setenv("CITATION_CHECK_ENABLED", "true")
    get_settings.cache_clear()

    async def _boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("judge unavailable")

    monkeypatch.setattr("app.guardrails.citations.check_citations", _boom)
    assert graph_nodes.citation_check_node is not None
    graph = _graph(StubResearch(), StubFactChecker(), StubCritic(), StubWriter())
    final = await graph.ainvoke(_initial_state())

    assert final["status"] == "complete"
    assert final["report"] is not None
    assert "error" in final["citation_check"]
