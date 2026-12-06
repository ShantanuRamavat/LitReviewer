"""
OpenAI LLM provider implementation.

Mirrors the Groq/Anthropic providers: wraps ``langchain_openai.ChatOpenAI``
and translates OpenAI SDK exceptions into the ``app.llm.exceptions`` hierarchy.

Reasoning models (``gpt-5*``, ``o1``/``o3``/``o4`` families) reject a custom
``temperature``; ``build_openai_chat_model`` omits it for those.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.llm.base import BaseLLMProvider, LLMMessage, LLMResponse
from app.llm.exceptions import (
    LLMAuthError,
    LLMBadRequestError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
)

logger = logging.getLogger(__name__)

_PROVIDER_NAME = "openai"
_FIXED_TEMPERATURE_PREFIXES = ("gpt-5", "o1", "o3", "o4")


def build_openai_chat_model(
    *, api_key: str, model: str, temperature: float, callbacks: list[Any] | None = None
) -> BaseChatModel:
    """Create a ``ChatOpenAI`` instance, omitting temperature for reasoning models."""
    from langchain_openai import ChatOpenAI  # noqa: PLC0415

    kwargs: dict[str, Any] = {"model": model, "api_key": api_key, "max_retries": 0}
    if not model.startswith(_FIXED_TEMPERATURE_PREFIXES):
        kwargs["temperature"] = temperature
    if callbacks:
        kwargs["callbacks"] = callbacks
    return ChatOpenAI(**kwargs)


class OpenAIProvider(BaseLLMProvider):
    """LLM provider backed by OpenAI via ``langchain-openai``."""

    def __init__(self, api_key: str, model: str, temperature: float) -> None:
        self._model_name = model
        self._llm = build_openai_chat_model(api_key=api_key, model=model, temperature=temperature)
        logger.info("OpenAIProvider initialised.", extra={"model": model})

    @property
    def provider_name(self) -> str:
        return _PROVIDER_NAME

    @property
    def model_name(self) -> str:
        return self._model_name

    def get_model(self) -> BaseChatModel:
        return self._llm

    async def complete(
        self,
        messages: list[LLMMessage],
        system_prompt: str | None = None,
    ) -> LLMResponse:
        import openai as openai_sdk  # noqa: PLC0415

        lc_messages = _to_langchain(messages, system_prompt)
        common = {"provider": _PROVIDER_NAME, "model": self._model_name}
        try:
            response: AIMessage = await self._llm.ainvoke(lc_messages)
        except openai_sdk.APITimeoutError as exc:
            raise LLMTimeoutError(detail=f"OpenAI request timed out: {exc}", **common) from exc
        except openai_sdk.RateLimitError as exc:
            raise LLMRateLimitError(detail=f"OpenAI rate limit exceeded: {exc}", **common) from exc
        except openai_sdk.AuthenticationError as exc:
            raise LLMAuthError(detail=f"OpenAI authentication failed: {exc}", **common) from exc
        except openai_sdk.BadRequestError as exc:
            raise LLMBadRequestError(detail=f"OpenAI bad request: {exc}", **common) from exc
        except openai_sdk.APIStatusError as exc:
            raise LLMServerError(detail=f"OpenAI API error: {exc}", **common) from exc
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                detail=f"Network timeout connecting to OpenAI: {exc}", **common
            ) from exc
        except httpx.ConnectError as exc:
            raise LLMServerError(detail=f"Could not connect to OpenAI: {exc}", **common) from exc

        content = response.content if isinstance(response.content, str) else str(response.content)
        usage = getattr(response, "usage_metadata", None) or {}
        return LLMResponse(
            content=content,
            model=self._model_name,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            total_tokens=usage.get("total_tokens"),
        )

    def __repr__(self) -> str:
        return f"OpenAIProvider(model={self._model_name!r})"


def _to_langchain(messages: list[LLMMessage], system_prompt: str | None) -> list[BaseMessage]:
    result: list[BaseMessage] = []
    if system_prompt:
        result.append(SystemMessage(content=system_prompt))
    for msg in messages:
        role = msg.role.lower()
        if role in ("ai", "assistant"):
            result.append(AIMessage(content=msg.content))
        elif role == "system":
            result.append(SystemMessage(content=msg.content))
        else:
            result.append(HumanMessage(content=msg.content))
    return result
