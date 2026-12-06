"""
Token and tool pricing used by the usage tracker.

Prices live in ``pricing.json`` next to this module so they can be updated
without touching code.  Unknown models return ``None`` (cost not tracked)
rather than a guessed number.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_PRICING_PATH = Path(__file__).with_name("pricing.json")
_warned: set[str] = set()


@lru_cache
def _load() -> dict[str, Any]:
    with _PRICING_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def model_price(provider: str, model: str) -> dict[str, float] | None:
    """Return ``{"input": $/1M, "output": $/1M}`` or None if unknown."""
    key = f"{provider}:{model}"
    price = _load()["models"].get(key)
    if price is None and key not in _warned:
        _warned.add(key)
        logger.warning("No price configured for %s; cost will be reported as null.", key)
    return price


def llm_cost(provider: str, model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Dollar cost of one LLM call, or None if the model has no configured price."""
    price = model_price(provider, model)
    if price is None:
        return None
    return (input_tokens * price["input"] + output_tokens * price["output"]) / 1_000_000


def tool_cost(tool_key: str) -> float | None:
    """Dollar cost of one tool call (e.g. ``"tavily:advanced"``)."""
    return _load()["tools"].get(tool_key)
