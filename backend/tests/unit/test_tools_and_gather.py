"""Function-calling tool definitions and the research gather step."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage

from app.agents.research.nodes import _gather_deterministic, _gather_with_tools, gather_node
from app.rag.memory import RecallResult
from app.rag.schemas import RetrievalResult
from app.tools.registry import RESEARCH_TOOLS, TOOLS_BY_NAME, tool_schemas
from app.tools.web_search import WebSearchResult


def _hit(
    url: str, text: str = "Relevant passage about qubits.", score: float = 0.8
) -> RetrievalResult:
    return RetrievalResult(
        text=text,
        source_url=url,
        score=score,
        chunk_index=0,
        session_id="s",
        doc_type="web",
        title="T",
        point_id="p",
        retrieval_score=score,
        rerank_score=score,
    )


STATE = {
    "query": "quantum error correction",
    "session_id": "s1",
    "mode": "general",
    "iteration": 0,
    "gap_hints": [],
    "prior_summary": "",
    "research_plan": ["surface code thresholds", "qLDPC codes"],
    "rag_results": [],
    "web_results": [],
    "tool_trace": [],
    "gather_method": "",
    "findings": [],
    "sources": {},
    "status": "gathering",
    "error": None,
}


# ---- tool schemas ----------------------------------------------------------


def test_both_tools_expose_json_schemas() -> None:
    schemas = {s["function"]["name"]: s for s in tool_schemas()}
    assert set(schemas) == {"search_knowledge_base", "web_search"}
    for schema in schemas.values():
        params = schema["function"]["parameters"]
        assert params["type"] == "object"
        assert "query" in params["properties"]
        assert schema["function"]["description"]
        json.dumps(schema)  # must be serialisable for the provider payload


def test_tool_descriptions_state_the_memory_first_policy() -> None:
    kb = TOOLS_BY_NAME["search_knowledge_base"].description.lower()
    web = TOOLS_BY_NAME["web_search"].description.lower()
    assert "before web_search" in kb
    assert "insufficient" in web


def test_tools_are_async_and_return_content_and_artifact() -> None:
    for tool in RESEARCH_TOOLS:
        assert tool.coroutine is not None
        assert tool.response_format == "content_and_artifact"


async def test_knowledge_base_tool_summarises_and_carries_full_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.tools.registry as registry

    async def _recall(query, k=8):  # noqa: ANN001
        return RecallResult(
            query=query,
            hits=[_hit(f"https://a.example/{i}") for i in range(8)],
            strong_hits=4,
            covered=True,
        )

    monkeypatch.setattr(registry, "recall", _recall)
    content, artifact = await registry._search_knowledge_base("surface code", k=8)

    assert "SUFFICIENT" in content
    assert content.count("<source") == 5, "only the top hits go into the prompt"
    assert len(artifact["results"]) == 8, "but the node receives everything"
    assert artifact["covered"] is True
    assert artifact["results"][0]["source_type"] == "rag"


async def test_web_search_tool_wraps_untrusted_content(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.tools.registry as registry

    async def _search(query, settings=None, max_results=8):  # noqa: ANN001
        return [
            WebSearchResult(
                title="Paper",
                url="https://w.example/1",
                content="Body text",
                score=0.9,
                injection_flags=2,
            )
        ]

    monkeypatch.setattr(registry, "web_search", _search)
    content, artifact = await registry._web_search("surface code", max_results=8)
    assert '<source id="w1" url="https://w.example/1">' in content
    assert artifact["results"][0]["injection_flags"] == 2


# ---- gather ----------------------------------------------------------------


async def test_deterministic_gather_skips_web_when_memory_covers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.agents.research.nodes as nodes

    searched: list[str] = []

    async def _recall(query, k=None, doc_types=None):  # noqa: ANN001
        covered = query == "surface code thresholds"
        return RecallResult(
            query=query,
            hits=[_hit("https://a.example/1")],
            strong_hits=3 if covered else 0,
            covered=covered,
        )

    async def _search(query, settings=None, max_results=None):  # noqa: ANN001
        searched.append(query)
        return [
            WebSearchResult(
                title="T", url=f"https://w.example/{len(searched)}", content="Body", score=0.5
            )
        ]

    monkeypatch.setattr(nodes, "recall", _recall)
    monkeypatch.setattr(nodes, "web_search", _search)

    result = await _gather_deterministic(STATE)  # type: ignore[arg-type]
    assert result["gather_method"] == "deterministic"
    assert searched == ["qLDPC codes"], "only the uncovered query hits the web"
    assert len(result["rag_results"]) == 2
    assert any(t["tool"] == "search_knowledge_base" and t["covered"] for t in result["tool_trace"])


async def test_tool_loop_executes_calls_and_collects_artifacts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.agents.research.nodes as nodes

    class _Model:
        def __init__(self) -> None:
            self.rounds = 0

        def bind_tools(self, tools):  # noqa: ANN001
            return self

        async def ainvoke(self, messages):  # noqa: ANN001
            self.rounds += 1
            if self.rounds == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_knowledge_base",
                            "args": {"query": "surface code"},
                            "id": "c1",
                        },
                        {"name": "web_search", "args": {"query": "qLDPC codes"}, "id": "c2"},
                    ],
                )
            return AIMessage(content="Gathered enough on both planned queries.")

    model = _Model()
    monkeypatch.setattr(nodes, "get_model_for_role", lambda role: model)

    async def _recall(query, k=8):  # noqa: ANN001
        return RecallResult(
            query=query, hits=[_hit("https://a.example/1")], strong_hits=1, covered=False
        )

    async def _search(query, settings=None, max_results=8):  # noqa: ANN001
        return [WebSearchResult(title="T", url="https://w.example/1", content="Body", score=0.7)]

    monkeypatch.setattr("app.tools.registry.recall", _recall)
    monkeypatch.setattr("app.tools.registry.web_search", _search)

    result = await _gather_with_tools(STATE)  # type: ignore[arg-type]
    assert result["gather_method"] == "tool_calling"
    assert len(result["rag_results"]) == 1
    assert len(result["web_results"]) == 1
    assert {t["tool"] for t in result["tool_trace"]} == {"search_knowledge_base", "web_search"}
    assert model.rounds == 2, "loop stops once the model stops calling tools"


async def test_gather_node_falls_back_when_tool_loop_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.agents.research.nodes as nodes

    async def _broken(state):  # noqa: ANN001
        raise RuntimeError("provider does not support tools")

    async def _fallback(state):  # noqa: ANN001
        return {
            "rag_results": [],
            "web_results": [{"text": "x", "source_url": "https://w.example/1", "score": 1.0}],
            "tool_trace": [],
            "gather_method": "deterministic",
        }

    monkeypatch.setattr(nodes, "_gather_with_tools", _broken)
    monkeypatch.setattr(nodes, "_gather_deterministic", _fallback)
    monkeypatch.setattr(nodes, "remember_web_results_background", lambda results, session_id: None)

    result = await gather_node(STATE)  # type: ignore[arg-type]
    assert result["gather_method"] == "deterministic"
    assert result["status"] == "synthesizing"


async def test_gather_node_falls_back_when_tool_loop_finds_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.agents.research.nodes as nodes

    async def _empty(state):  # noqa: ANN001
        return {
            "rag_results": [],
            "web_results": [],
            "tool_trace": [],
            "gather_method": "tool_calling",
        }

    async def _fallback(state):  # noqa: ANN001
        return {
            "rag_results": [{"text": "x", "source_url": "https://a.example/1", "score": 1.0}],
            "web_results": [],
            "tool_trace": [],
            "gather_method": "deterministic",
        }

    monkeypatch.setattr(nodes, "_gather_with_tools", _empty)
    monkeypatch.setattr(nodes, "_gather_deterministic", _fallback)
    monkeypatch.setattr(nodes, "remember_web_results_background", lambda results, session_id: None)

    result = await gather_node(STATE)  # type: ignore[arg-type]
    assert result["gather_method"] == "deterministic"
    assert result["rag_results"]


async def test_gather_node_deduplicates_web_results_by_url(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.agents.research.nodes as nodes

    async def _dupes(state):  # noqa: ANN001
        return {
            "rag_results": [],
            "web_results": [
                {"text": "a", "source_url": "https://w.example/1", "score": 0.5},
                {"text": "b", "source_url": "https://w.example/1", "score": 0.9},
            ],
            "tool_trace": [],
            "gather_method": "tool_calling",
        }

    monkeypatch.setattr(nodes, "_gather_with_tools", _dupes)
    monkeypatch.setattr(nodes, "remember_web_results_background", lambda results, session_id: None)
    result = await gather_node(STATE)  # type: ignore[arg-type]
    assert len(result["web_results"]) == 1
    assert result["web_results"][0]["score"] == 0.9, "the better-scoring duplicate wins"
