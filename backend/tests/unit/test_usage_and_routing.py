"""Cost/latency tracking, per-role model routing, and the prompt registry."""

from __future__ import annotations

import asyncio
import uuid

import pytest

from app.llm.pricing import llm_cost, model_price, tool_cost
from app.llm.registry import ROLES, parse_spec, resolve_spec
from app.observability.usage import (
    ROLE_TO_AGENT,
    UsageCallbackHandler,
    agent_span,
    current_recorder,
    record_llm,
    record_tool,
    track_usage,
)
from app.prompts import active_prompts, get_prompt, list_versions, load_registry, prompt_fingerprint

# ---- pricing ---------------------------------------------------------------


def test_known_model_cost_is_computed_per_million_tokens() -> None:
    price = model_price("openai", "gpt-4o-mini")
    assert price == {"input": 0.15, "output": 0.60}
    assert llm_cost("openai", "gpt-4o-mini", 1_000_000, 1_000_000) == pytest.approx(0.75)


def test_unknown_model_returns_none_rather_than_a_guess() -> None:
    assert model_price("groq", "not-a-real-model") is None
    assert llm_cost("groq", "not-a-real-model", 1000, 1000) is None


def test_tool_cost_lookup() -> None:
    assert tool_cost("tavily:advanced") == 0.016
    assert tool_cost("unknown:tool") is None


# ---- usage recorder --------------------------------------------------------


def test_events_are_attributed_per_agent_and_model() -> None:
    with track_usage("session-1") as recorder:
        record_llm(
            role="planner",
            provider="openai",
            model="gpt-4o-mini",
            input_tokens=1000,
            output_tokens=500,
            latency_s=1.0,
        )
        record_llm(
            role="writer",
            provider="anthropic",
            model="claude-sonnet-4-6",
            input_tokens=2000,
            output_tokens=3000,
            latency_s=4.0,
        )
        record_tool("web_search", latency_s=2.0, cost_usd=0.016)
        record_tool("web_search", latency_s=0.01, cache_hit=True, cost_usd=0.0)

    summary = recorder.summary()
    assert summary["llm_calls"] == 2
    assert summary["tool_calls"] == 2
    assert summary["cache_hits"] == 1
    assert summary["input_tokens"] == 3000
    assert summary["output_tokens"] == 3500
    assert summary["by_agent"]["research"]["llm_calls"] == 1
    assert summary["by_agent"]["writer"]["output_tokens"] == 3000
    assert "openai:gpt-4o-mini" in summary["by_model"]
    assert summary["by_tool"]["web_search"]["cache_hits"] == 1
    # 1000*0.15/1e6 + 500*0.6/1e6 = 0.00045 ; 2000*3/1e6 + 3000*15/1e6 = 0.051 ; +0.016 tool
    assert summary["total_cost_usd"] == pytest.approx(0.06745, abs=1e-6)
    assert summary["cost_complete"] is True


def test_unknown_model_marks_cost_incomplete() -> None:
    with track_usage() as recorder:
        record_llm(
            role="critic",
            provider="groq",
            model="mystery-model",
            input_tokens=10,
            output_tokens=10,
            latency_s=0.1,
        )
    summary = recorder.summary()
    assert summary["cost_complete"] is False
    assert summary["input_tokens"] == 10
    assert summary["total_cost_usd"] is None  # not silently reported as $0


def test_recording_without_a_recorder_is_a_noop() -> None:
    assert current_recorder() is None
    record_tool("web_search", latency_s=1.0)  # must not raise


def test_recorder_is_isolated_per_context() -> None:
    """Two concurrent reports must not mix their costs."""

    async def one(label: str, tokens: int) -> dict:
        with track_usage(label) as recorder:
            await asyncio.sleep(0)
            record_llm(
                role="writer",
                provider="openai",
                model="gpt-4o-mini",
                input_tokens=tokens,
                output_tokens=0,
                latency_s=0.1,
            )
            await asyncio.sleep(0)
            return recorder.summary()

    async def main() -> list[dict]:
        return await asyncio.gather(one("a", 100), one("b", 900))

    first, second = asyncio.run(main())
    assert first["input_tokens"] == 100
    assert second["input_tokens"] == 900


def test_agent_span_records_wall_time_and_tags_tools() -> None:
    async def main() -> dict:
        with track_usage() as recorder:
            async with agent_span("research"):
                record_tool("web_search", latency_s=0.5, cost_usd=0.016)
            return recorder.summary()

    summary = asyncio.run(main())
    assert summary["by_agent"]["research"]["wall_seconds"] >= 0
    assert summary["by_tool"]["web_search"]["calls"] == 1


def test_callback_handler_extracts_usage_metadata() -> None:
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, LLMResult

    async def main() -> dict:
        handler = UsageCallbackHandler(
            role="synthesizer", provider="groq", model="llama-3.3-70b-versatile"
        )
        run_id = uuid.uuid4()
        message = AIMessage(
            content="hi",
            usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
        )
        result = LLMResult(generations=[[ChatGeneration(message=message)]])
        with track_usage() as recorder:
            await handler.on_chat_model_start({}, [], run_id=run_id)
            await handler.on_llm_end(result, run_id=run_id)
            return recorder.summary()

    summary = asyncio.run(main())
    assert summary["input_tokens"] == 120
    assert summary["output_tokens"] == 30
    assert summary["by_agent"]["research"]["llm_calls"] == 1


def test_every_role_maps_to_an_agent() -> None:
    assert set(ROLES) == set(ROLE_TO_AGENT)


# ---- routing ---------------------------------------------------------------


def test_bare_provider_spec_uses_provider_default_model(settings) -> None:
    assert parse_spec("groq", settings).model == settings.groq_model


def test_explicit_model_spec_is_respected(settings) -> None:
    spec = parse_spec("openai:gpt-4.1-mini", settings)
    assert (spec.provider, spec.model) == ("openai", "gpt-4.1-mini")
    assert str(spec) == "openai:gpt-4.1-mini"


def test_unknown_provider_is_rejected(settings) -> None:
    from app.core.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError):
        parse_spec("notaprovider:model", settings)


def test_role_override_beats_global_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.config import get_settings

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("MODEL_PLANNER", "openai:gpt-4o-mini")
    get_settings.cache_clear()
    settings = get_settings()
    assert str(resolve_spec("planner", settings)) == "openai:gpt-4o-mini"
    assert resolve_spec("writer", settings).provider == "groq"


def test_legacy_agent_provider_override_still_applies(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.config import get_settings

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("WRITER_LLM_PROVIDER", "anthropic")
    get_settings.cache_clear()
    settings = get_settings()
    assert resolve_spec("writer", settings).provider == "anthropic"
    assert resolve_spec("critic", settings).provider == "groq"


def test_invalid_model_spec_fails_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic import ValidationError

    from app.config import get_settings

    monkeypatch.setenv("MODEL_WRITER", "mistral:large")
    get_settings.cache_clear()
    with pytest.raises(ValidationError):
        get_settings()


# ---- prompts ---------------------------------------------------------------


def test_every_registry_entry_resolves_to_a_file() -> None:
    for name, version in load_registry().items():
        prompt = get_prompt(name)
        assert prompt.version == version
        assert prompt.text.strip()
        assert version in list_versions(name)


def test_prompt_pin_overrides_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.config import get_settings

    monkeypatch.setenv("PROMPT_VERSIONS", '{"research/planner": "v1"}')
    get_settings.cache_clear()
    assert get_prompt("research/planner").version == "v1"
    assert active_prompts()["research/planner"] == "v1"


def test_template_variables_render_and_unknown_braces_survive() -> None:
    prompt = get_prompt("research/planner", version="v2")
    rendered = prompt.render(current_year=2026, last_year=2025)
    assert "2026" in rendered and "$current_year" not in rendered
    assert get_prompt("research/synthesizer").render().strip()  # no variables → unchanged


def test_fingerprint_changes_with_pinned_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.config import get_settings

    get_settings.cache_clear()
    before = prompt_fingerprint()
    monkeypatch.setenv("PROMPT_VERSIONS", '{"research/planner": "v1"}')
    get_settings.cache_clear()
    assert prompt_fingerprint() != before


def test_missing_prompt_raises() -> None:
    with pytest.raises(KeyError):
        get_prompt("nope/missing")


# ---- structured output across providers ------------------------------------


class _FakeStructured:
    """Stands in for model.with_structured_output(schema) for one method."""

    def __init__(self, fail_with: Exception | None = None) -> None:
        self.fail_with = fail_with
        self.calls = 0

    async def ainvoke(self, messages):  # noqa: ANN001, ANN201
        self.calls += 1
        if self.fail_with is not None:
            raise self.fail_with
        return {"ok": True}


class _FakeModel:
    def __init__(self, per_method: dict[str | None, _FakeStructured]) -> None:
        self.per_method = per_method
        self.bindings: list[str | None] = []

    def with_structured_output(self, schema, method=None):  # noqa: ANN001, ANN201
        self.bindings.append(method)
        return self.per_method[method]


class _Schema:
    pass


def test_groq_tries_json_schema_before_function_calling() -> None:
    from app.llm.registry import structured_methods_for

    assert structured_methods_for("groq")[0] == "json_schema"
    assert "function_calling" in structured_methods_for("groq")
    # Other providers keep LangChain's default.
    assert structured_methods_for("anthropic") == (None,)
    assert structured_methods_for("openai") == (None,)


def test_runner_falls_back_and_remembers_the_working_method() -> None:
    from app.llm.registry import StructuredRunner

    tool_error = Exception(
        "Error code: 400 - tool call validation failed: attempted to call tool 'planner' "
        "which was not in request.tools"
    )
    model = _FakeModel({"json_schema": _FakeStructured(tool_error), "function_calling": _FakeStructured()})
    runner = StructuredRunner(model, _Schema, ("json_schema", "function_calling"))

    assert asyncio.run(runner.ainvoke(["m"])) == {"ok": True}
    assert model.bindings == ["json_schema", "function_calling"]

    # Second call goes straight to the method that worked.
    assert asyncio.run(runner.ainvoke(["m"])) == {"ok": True}
    assert model.per_method["json_schema"].calls == 1, "failed method is not retried"
    assert model.per_method["function_calling"].calls == 2


def test_rate_limit_is_reraised_not_treated_as_a_schema_problem() -> None:
    from app.llm.registry import StructuredRunner

    rate_limited = Exception("Error code: 429 - rate_limit_exceeded: please try again in 12s")
    model = _FakeModel({"json_schema": _FakeStructured(rate_limited), "function_calling": _FakeStructured()})
    runner = StructuredRunner(model, _Schema, ("json_schema", "function_calling"))

    with pytest.raises(Exception, match="rate_limit_exceeded"):
        asyncio.run(runner.ainvoke(["m"]))
    assert model.bindings == ["json_schema"], "must not burn the fallback on a rate limit"


def test_last_error_is_raised_when_every_method_fails() -> None:
    from app.llm.registry import StructuredRunner

    model = _FakeModel({
        "json_schema": _FakeStructured(Exception("schema unsupported")),
        "function_calling": _FakeStructured(Exception("final failure")),
    })
    runner = StructuredRunner(model, _Schema, ("json_schema", "function_calling"))
    with pytest.raises(Exception, match="final failure"):
        asyncio.run(runner.ainvoke(["m"]))
