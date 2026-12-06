"""
Model registry — the single place where chat models are constructed.

Every LLM job in the system has a *role* (planner, synthesizer, writer, …).
``get_model_for_role(role)`` resolves the role to a ``provider:model`` spec
and returns a LangChain ``BaseChatModel`` with usage tracking attached.

Resolution order for a role
---------------------------
1. ``settings.model_<role>``            e.g. MODEL_PLANNER=groq:llama-3.1-8b-instant
2. ``settings.<agent>_llm_provider``    legacy per-agent provider override
3. ``settings.llm_provider``            global default

A spec without a model part (``"anthropic"``) uses that provider's default
model from settings (``ANTHROPIC_MODEL`` etc.).

Agents never import provider SDKs — they call ``get_model_for_role`` and use
``.with_structured_output()`` / ``.bind_tools()`` / ``.ainvoke()`` on the
result, so any role can run on OpenAI, Anthropic, Groq/Llama or Gemini.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel

from app.config import SUPPORTED_PROVIDERS, Settings, get_settings
from app.core.exceptions import ConfigurationError
from app.llm.exceptions import LLMProviderNotConfiguredError
from app.observability.usage import ROLE_TO_AGENT, UsageCallbackHandler

logger = logging.getLogger(__name__)

ROLES: tuple[str, ...] = tuple(ROLE_TO_AGENT)

# How each provider should be asked for schema-valid JSON, best first.
#
# Providers differ in what they honour. Groq's gpt-oss models, asked through
# LangChain's default (forced function calling), sometimes invent their own
# tool name — the server then rejects the call with
# "attempted to call tool 'planner' which was not in request.tools" even
# though the generated arguments were correct. Native json_schema response
# formatting avoids tool calling altogether, so it is tried first there.
#
# ``None`` means "LangChain's default for this provider".
_STRUCTURED_METHODS: dict[str, tuple[str | None, ...]] = {
    "groq": ("json_schema", "function_calling", "json_mode"),
}
_DEFAULT_STRUCTURED_METHODS: tuple[str | None, ...] = (None,)

_RATE_LIMIT_MARKERS = ("rate_limit_exceeded", "rate_limit_error", "RESOURCE_EXHAUSTED", "429")

_cache: dict[tuple[str, str, str], BaseChatModel] = {}


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model: str

    def __str__(self) -> str:
        return f"{self.provider}:{self.model}"


def parse_spec(spec: str, settings: Settings | None = None) -> ModelSpec:
    """Parse ``"provider[:model]"`` into a ``ModelSpec`` using settings defaults."""
    settings = settings or get_settings()
    provider, _, model = spec.partition(":")
    provider = provider.strip().lower()
    if provider not in SUPPORTED_PROVIDERS:
        raise ConfigurationError(f"Unknown LLM provider in model spec {spec!r}.")
    return ModelSpec(
        provider=provider, model=model.strip() or getattr(settings, f"{provider}_model")
    )


def resolve_spec(role: str, settings: Settings | None = None) -> ModelSpec:
    """Return the model spec a role will use (see module docstring for order)."""
    settings = settings or get_settings()
    explicit = getattr(settings, f"model_{role}", "")
    if explicit:
        return parse_spec(explicit, settings)
    agent = ROLE_TO_AGENT.get(role, role)
    override = getattr(settings, f"{agent}_llm_provider", "")
    return parse_spec(override or settings.llm_provider, settings)


def get_model_for_role(role: str, *, spec: str | ModelSpec | None = None) -> BaseChatModel:
    """Return a cached chat model for ``role`` (optionally forcing a spec).

    Models are cached per (role, provider, model) so each instance carries a
    callback that knows which role it serves — that is what makes per-agent
    cost attribution possible.
    """
    settings = get_settings()
    if spec is None:
        resolved = resolve_spec(role, settings)
    elif isinstance(spec, str):
        resolved = parse_spec(spec, settings)
    else:
        resolved = spec

    key = (role, resolved.provider, resolved.model)
    if key not in _cache:
        callback = UsageCallbackHandler(role=role, provider=resolved.provider, model=resolved.model)
        _cache[key] = build_chat_model(resolved, settings, callbacks=[callback])
        logger.info("Model built for role.", extra={"role": role, "model": str(resolved)})
    return _cache[key]


class StructuredRunner:
    """Invoke a model for structured output, falling back across methods.

    Exposes ``ainvoke`` so it drops in wherever a
    ``.with_structured_output(...)`` model was used before.

    The first method that succeeds is remembered for this runner, so the
    fallback costs one failed request per (model, schema) at most. Rate-limit
    errors are re-raised immediately instead of being treated as a schema
    problem, so the caller's backoff still applies.
    """

    def __init__(self, model: BaseChatModel, schema: type, methods: tuple[str | None, ...]) -> None:
        self._model = model
        self._schema = schema
        self._methods = methods or _DEFAULT_STRUCTURED_METHODS
        self._bound: dict[str | None, Any] = {}
        self._working: str | None = None
        self._have_working = False

    def _bind(self, method: str | None) -> Any:
        if method not in self._bound:
            self._bound[method] = (
                self._model.with_structured_output(self._schema)
                if method is None
                else self._model.with_structured_output(self._schema, method=method)
            )
        return self._bound[method]

    async def ainvoke(self, messages: Any) -> Any:
        methods = (self._working,) if self._have_working else self._methods
        last_error: Exception | None = None
        for method in methods:
            try:
                result = await self._bind(method).ainvoke(messages)
            except Exception as exc:
                if any(marker in str(exc) for marker in _RATE_LIMIT_MARKERS):
                    raise
                last_error = exc
                logger.warning(
                    "Structured output failed; trying the next method.",
                    extra={"schema": getattr(self._schema, "__name__", str(self._schema)),
                           "method": method or "default", "error": str(exc)[:200]},
                )
                continue
            self._working, self._have_working = method, True
            return result
        assert last_error is not None
        raise last_error


def structured_methods_for(provider: str) -> tuple[str | None, ...]:
    return _STRUCTURED_METHODS.get(provider, _DEFAULT_STRUCTURED_METHODS)


def structured_model(role: str, schema: type, *, spec: str | ModelSpec | None = None) -> StructuredRunner:
    """Return a runner that asks ``role``'s model for output matching ``schema``."""
    if spec is None:
        resolved = resolve_spec(role)
    elif isinstance(spec, str):
        resolved = parse_spec(spec)
    else:
        resolved = spec
    return StructuredRunner(
        get_model_for_role(role, spec=resolved), schema, structured_methods_for(resolved.provider)
    )


def get_model_for_agent(agent: str) -> BaseChatModel:
    """Backward-compatible alias: agent name used as role."""
    return get_model_for_role(agent)


def clear_model_cache() -> None:
    """Drop cached models (used by eval scripts that switch models at runtime)."""
    _cache.clear()


def describe_routing(settings: Settings | None = None) -> dict[str, str]:
    """Return ``{role: "provider:model"}`` — handy for logs, health and eval reports."""
    settings = settings or get_settings()
    return {role: str(resolve_spec(role, settings)) for role in ROLES}


def build_chat_model(
    spec: ModelSpec, settings: Settings, *, callbacks: list[Any] | None = None
) -> BaseChatModel:
    """Instantiate a LangChain chat model for ``spec`` (no caching)."""
    provider, model = spec.provider, spec.model
    key = getattr(settings, f"{provider}_api_key").get_secret_value()
    if not key:
        raise LLMProviderNotConfiguredError(
            detail=f"{provider.upper()}_API_KEY is not set but model {spec} was requested.",
            provider=provider,
        )
    temperature = getattr(settings, f"{provider}_temperature")
    cb = {"callbacks": callbacks} if callbacks else {}

    if provider == "groq":
        from langchain_groq import ChatGroq  # noqa: PLC0415

        return ChatGroq(model=model, api_key=key, temperature=temperature, max_retries=0, **cb)

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic  # noqa: PLC0415

        return ChatAnthropic(
            model=model,
            api_key=key,
            temperature=temperature,
            max_retries=0,
            max_tokens=16_000,
            **cb,
        )

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI  # noqa: PLC0415

        return ChatGoogleGenerativeAI(
            model=model, google_api_key=key, temperature=temperature, max_retries=0, **cb
        )

    if provider == "openai":
        from app.llm.providers.openai import build_openai_chat_model  # noqa: PLC0415

        return build_openai_chat_model(
            api_key=key, model=model, temperature=temperature, callbacks=callbacks
        )

    raise ConfigurationError(f"Unknown LLM provider: {provider!r}")
