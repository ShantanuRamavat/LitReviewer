"""Shared pytest fixtures.

The tests here are offline: no API keys, no Docker, no model downloads.
Anything that needs a real provider or a real Qdrant server is skipped.
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("GROQ_API_KEY", "test-key")
os.environ.setdefault("TAVILY_API_KEY", "test-key")
os.environ.setdefault("LLM_PROVIDER", "groq")


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    """Each test gets fresh settings so env overrides cannot leak between tests."""
    from app.config import get_settings
    from app.llm.registry import clear_model_cache

    get_settings.cache_clear()
    clear_model_cache()
    yield
    get_settings.cache_clear()
    clear_model_cache()


@pytest.fixture
def settings():
    from app.config import get_settings

    return get_settings()
