"""Context compression, the cache layer, and workflow finding selection."""

from __future__ import annotations

import asyncio

import pytest

from app.cache import (
    cache_get,
    cache_set,
    clear_memory_cache,
    decode_vector,
    encode_vector,
    make_key,
)
from app.context.compression import compress_findings, count_tokens, format_findings_raw
from app.graph.nodes import merge_findings, select_findings_for_writing

FINDINGS = [
    {
        "text": "Surface codes are the leading approach to fault tolerance. They need many physical qubits.",
        "source_url": "https://a.example/paper1",
        "relevance_score": 0.9,
        "verified": True,
        "confidence": 0.8,
        "verification_note": "Confirmed by two sources.",
    },
    {
        "text": "Surface codes are the leading approach to fault tolerance. They need many physical qubits.",
        "source_url": "https://a.example/paper1",
        "relevance_score": 0.9,
        "verified": True,
        "confidence": 0.8,
        "verification_note": "Duplicate.",
    },
    {
        "text": "Transmon qubits operate at millikelvin temperatures in dilution refrigerators.",
        "source_url": "https://b.example/paper2",
        "relevance_score": 0.7,
        "verified": False,
        "confidence": 0.2,
        "verification_note": "Contradicted.",
    },
]


# ---- compression -----------------------------------------------------------


def test_token_counting_is_monotonic() -> None:
    assert count_tokens("hello world") > 0
    assert count_tokens("hello world " * 50) > count_tokens("hello world")


def test_extractive_compression_shrinks_and_keeps_sources() -> None:
    result = asyncio.run(compress_findings(FINDINGS, "extractive"))
    assert result.method == "extractive"
    assert result.compressed_tokens < result.raw_tokens
    assert result.saved_tokens > 0
    assert "https://a.example/paper1" in result.text
    assert "https://b.example/paper2" in result.text
    # Near-duplicate claims collapse to one line.
    assert result.text.lower().count("surface codes are the leading approach") == 1


def test_off_mode_passes_raw_text_through() -> None:
    result = asyncio.run(compress_findings(FINDINGS, "off"))
    assert result.method == "off"
    assert result.text == format_findings_raw(FINDINGS)
    assert result.saved_tokens == 0


def test_empty_findings_are_safe() -> None:
    result = asyncio.run(compress_findings([], "extractive"))
    assert result.text == ""
    assert result.saved_tokens == 0


def test_llm_compression_falls_back_to_extractive_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.context.compression as mod

    async def _boom(findings, max_words):  # noqa: ANN001
        raise RuntimeError("provider down")

    monkeypatch.setattr(mod, "_llm_summary", _boom)
    result = asyncio.run(compress_findings(FINDINGS, "llm"))
    assert result.method == "extractive"
    assert result.text


def test_llm_compression_uses_model_output(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.context.compression as mod

    async def _summary(findings, max_words):  # noqa: ANN001
        return "- compressed note (https://a.example/paper1)"

    monkeypatch.setattr(mod, "_llm_summary", _summary)
    result = asyncio.run(compress_findings(FINDINGS, "llm"))
    assert result.method == "llm"
    assert "compressed note" in result.text


# ---- cache -----------------------------------------------------------------


def test_cache_roundtrip_and_key_stability() -> None:
    clear_memory_cache()
    key = make_key("tavily", "quantum error correction", "8")
    assert key == make_key("tavily", "quantum error correction", "8")
    assert key != make_key("tavily", "quantum error correction", "9")

    async def main() -> tuple[str | None, str | None]:
        miss = await cache_get(key)
        await cache_set(key, "payload", 60)
        return miss, await cache_get(key)

    miss, hit = asyncio.run(main())
    assert miss is None
    assert hit == "payload"


def test_expired_entry_is_a_miss() -> None:
    clear_memory_cache()
    key = make_key("emb", "x")

    async def main() -> str | None:
        await cache_set(key, "stale", 0)
        await asyncio.sleep(0.01)
        return await cache_get(key)

    assert asyncio.run(main()) is None


def test_cache_disabled_never_stores(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.config import get_settings

    clear_memory_cache()
    monkeypatch.setenv("CACHE_ENABLED", "false")
    get_settings.cache_clear()
    key = make_key("tavily", "disabled")

    async def main() -> str | None:
        await cache_set(key, "value", 60)
        return await cache_get(key)

    assert asyncio.run(main()) is None


def test_vector_encoding_roundtrip() -> None:
    vector = [0.0, 0.5, -0.25, 1.0]
    restored = decode_vector(encode_vector(vector))
    assert restored == pytest.approx(vector, abs=1e-6)


# ---- finding selection -----------------------------------------------------


def test_merge_findings_deduplicates_across_iterations() -> None:
    merged = merge_findings(FINDINGS[:1], FINDINGS)
    assert len(merged) == 2  # the exact duplicate is dropped, the new one kept


def test_merge_findings_treats_trailing_slash_as_same_source() -> None:
    a = [{"source_url": "https://a.example/x", "text": "same claim"}]
    b = [{"source_url": "https://a.example/x/", "text": "same claim"}]
    assert len(merge_findings(a, b)) == 1


def test_disputed_findings_are_dropped_before_writing(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.config import get_settings

    monkeypatch.setenv("DROP_DISPUTED_FINDINGS", "true")
    get_settings.cache_clear()
    state = {"all_findings": FINDINGS, "verified_findings": [], "findings": []}
    selected = select_findings_for_writing(state)  # type: ignore[arg-type]
    assert all(f["verified"] for f in selected)
    assert len(selected) == 2


def test_writer_is_never_starved_when_everything_is_disputed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.config import get_settings

    monkeypatch.setenv("DROP_DISPUTED_FINDINGS", "true")
    get_settings.cache_clear()
    disputed = [dict(f, verified=False) for f in FINDINGS]
    selected = select_findings_for_writing(
        {"all_findings": disputed, "verified_findings": [], "findings": []}
    )  # type: ignore[arg-type]
    assert len(selected) == len(disputed)


def test_findings_are_sorted_by_relevance() -> None:
    selected = select_findings_for_writing(
        {"all_findings": FINDINGS, "verified_findings": [], "findings": []}
    )  # type: ignore[arg-type]
    scores = [f["relevance_score"] for f in selected]
    assert scores == sorted(scores, reverse=True)
