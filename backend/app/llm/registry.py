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
