"""
Per-report cost and latency tracking.

Every LLM call, tool call (Tavily, retrieval, reranking) and cache lookup is
recorded into the ``UsageRecorder`` bound to the current asyncio context.

How attribution works
---------------------
- ``ResearchWorkflow.run()`` opens ``track_usage(session_id)``, which binds a
  fresh recorder to a ``ContextVar``.  LangGraph runs nodes as asyncio tasks,
  and tasks copy the context when created, so every call made while producing
  one report lands in that report's recorder — even with concurrent reports.
- LLM calls are captured by ``UsageCallbackHandler``, a LangChain callback
  attached to every chat model built by ``app.llm.registry``.  Each model
  instance is built per *role* (planner, writer, …) so the handler knows which
  job the tokens were spent on.
- Agent wall-clock time is recorded with ``agent_span("research")``.

Nothing here raises: if no recorder is bound (e.g. a unit test calling a node
directly) the events are dropped silently.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.outputs import LLMResult

# Role → agent mapping used for the per-agent rollup.
ROLE_TO_AGENT: dict[str, str] = {
    "planner": "research",
    "tool_agent": "research",
    "synthesizer": "research",
    "factchecker": "factchecker",
    "critic": "critic",
    "writer": "writer",
    "citation_judge": "citation_checker",
    "compressor": "context",
    "qa": "qa",
    "eval_judge": "eval",
}


@dataclass
class UsageEvent:
    kind: str  # "llm" | "tool" | "span"
    name: str  # role for llm, tool name for tool, agent for span
    agent: str
    provider: str = ""
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = 0.0
    latency_s: float = 0.0
    cache_hit: bool = False
    ts: float = field(default_factory=time.time)


class UsageRecorder:
    """Accumulates usage events for one unit of work (normally one report)."""

    def __init__(self, label: str = "") -> None:
        self.label = label
        self.events: list[UsageEvent] = []
        self.started = time.monotonic()

    # ---- recording -----------------------------------------------------------

    def add(self, event: UsageEvent) -> None:
        self.events.append(event)

    # ---- reporting -----------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        """Roll events up into totals, per-agent, per-model and per-tool views."""
        llm = [e for e in self.events if e.kind == "llm"]
        tools = [e for e in self.events if e.kind == "tool"]
        spans = [e for e in self.events if e.kind == "span"]

        def _cost(events: list[UsageEvent]) -> float | None:
            if any(e.cost_usd is None for e in events):
                known = sum(e.cost_usd or 0.0 for e in events)
                return round(known, 6) if known else None
            return round(sum(e.cost_usd or 0.0 for e in events), 6)

        by_agent: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "llm_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
                "llm_seconds": 0.0,
                "wall_seconds": 0.0,
            }
        )
        for e in llm:
            a = by_agent[e.agent]
            a["llm_calls"] += 1
            a["input_tokens"] += e.input_tokens
            a["output_tokens"] += e.output_tokens
            a["cost_usd"] += e.cost_usd or 0.0
            a["llm_seconds"] += e.latency_s
        for e in tools:
            by_agent[e.agent]["cost_usd"] += e.cost_usd or 0.0
        for e in spans:
            by_agent[e.agent]["wall_seconds"] += e.latency_s

        by_model: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
                "seconds": 0.0,
            }
        )
        for e in llm:
            m = by_model[f"{e.provider}:{e.model}"]
            m["calls"] += 1
            m["input_tokens"] += e.input_tokens
            m["output_tokens"] += e.output_tokens
            m["cost_usd"] += e.cost_usd or 0.0
            m["seconds"] += e.latency_s

        by_tool: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"calls": 0, "cache_hits": 0, "cost_usd": 0.0, "seconds": 0.0}
        )
        for e in tools:
            t = by_tool[e.name]
            t["calls"] += 1
            t["cache_hits"] += int(e.cache_hit)
            t["cost_usd"] += e.cost_usd or 0.0
            t["seconds"] += e.latency_s

        def _round(d: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
            return {
                k: {kk: (round(vv, 6) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                for k, v in sorted(d.items())
            }

        return {
            "total_cost_usd": _cost(llm + tools),
            "llm_cost_usd": _cost(llm),
            "tool_cost_usd": _cost(tools),
            "cost_complete": all(e.cost_usd is not None for e in llm + tools),
            "input_tokens": sum(e.input_tokens for e in llm),
            "output_tokens": sum(e.output_tokens for e in llm),
            "llm_calls": len(llm),
            "tool_calls": len(tools),
            "cache_hits": sum(1 for e in tools if e.cache_hit),
            "wall_seconds": round(time.monotonic() - self.started, 3),
            "by_agent": _round(by_agent),
            "by_model": _round(by_model),
            "by_tool": _round(by_tool),
        }

    def to_events(self) -> list[dict[str, Any]]:
        return [asdict(e) for e in self.events]


_current: ContextVar[UsageRecorder | None] = ContextVar("usage_recorder", default=None)
_current_agent: ContextVar[str] = ContextVar("usage_agent", default="unknown")


def current_recorder() -> UsageRecorder | None:
    return _current.get()


@contextmanager
def track_usage(label: str = "") -> Iterator[UsageRecorder]:
    """Bind a fresh recorder to the current context for the duration of the block."""
    recorder = UsageRecorder(label)
    token = _current.set(recorder)
    try:
        yield recorder
    finally:
        _current.reset(token)


@asynccontextmanager
async def agent_span(agent: str) -> AsyncIterator[None]:
    """Record wall-clock time for an agent and attribute tool calls inside it."""
    token = _current_agent.set(agent)
    start = time.monotonic()
    try:
        yield
    finally:
        _current_agent.reset(token)
        rec = _current.get()
        if rec is not None:
            rec.add(
                UsageEvent(kind="span", name=agent, agent=agent, latency_s=time.monotonic() - start)
            )


def record_tool(
    name: str, *, latency_s: float, cost_usd: float | None = 0.0, cache_hit: bool = False
) -> None:
    rec = _current.get()
    if rec is not None:
        rec.add(
            UsageEvent(
                kind="tool",
                name=name,
                agent=_current_agent.get(),
                latency_s=latency_s,
                cost_usd=cost_usd,
                cache_hit=cache_hit,
            )
        )


def record_llm(
    *, role: str, provider: str, model: str, input_tokens: int, output_tokens: int, latency_s: float
) -> None:
    # Imported here, not at module level: app.llm imports this module, so a
    # top-level import would be circular.
    from app.llm.pricing import llm_cost  # noqa: PLC0415

    rec = _current.get()
    if rec is not None:
        rec.add(
            UsageEvent(
                kind="llm",
                name=role,
                agent=ROLE_TO_AGENT.get(role, role),
                provider=provider,
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=llm_cost(provider, model, input_tokens, output_tokens),
                latency_s=latency_s,
            )
        )


class UsageCallbackHandler(AsyncCallbackHandler):
    """LangChain callback that records tokens, cost and latency for each LLM call."""

    def __init__(self, role: str, provider: str, model: str) -> None:
        self.role = role
        self.provider = provider
        self.model = model
        self._starts: dict[UUID, float] = {}

    async def on_chat_model_start(
        self, serialized: Any, messages: Any, *, run_id: UUID, **kw: Any
    ) -> None:
        self._starts[run_id] = time.monotonic()

    async def on_llm_start(self, serialized: Any, prompts: Any, *, run_id: UUID, **kw: Any) -> None:
        self._starts[run_id] = time.monotonic()

    async def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kw: Any) -> None:
        latency = time.monotonic() - self._starts.pop(run_id, time.monotonic())
        input_tokens, output_tokens = _extract_tokens(response)
        record_llm(
            role=self.role,
            provider=self.provider,
            model=self.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_s=latency,
        )

    async def on_llm_error(self, error: BaseException, *, run_id: UUID, **kw: Any) -> None:
        self._starts.pop(run_id, None)


def _extract_tokens(response: LLMResult) -> tuple[int, int]:
    """Pull token counts from a LangChain result, across provider formats."""
    for gen_list in response.generations:
        for gen in gen_list:
            msg = getattr(gen, "message", None)
            usage = getattr(msg, "usage_metadata", None)
            if usage:
                return int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
    llm_output = response.llm_output or {}
    usage = llm_output.get("token_usage") or llm_output.get("usage") or {}
    inp = usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0
    out = usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
    return int(inp), int(out)
