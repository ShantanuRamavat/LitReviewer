"""
Context compression for findings carried across research iterations.

Problem: on every loop of research → fact-check → critique, the critic (and
the next research plan) need to know what earlier iterations already found.
Passing every earlier finding verbatim grows the prompt linearly with
iterations and repeats near-duplicate claims.

``compress_findings`` turns earlier findings into a compact memory note:

- ``off``        — raw text, every field (baseline for measurement)
- ``extractive`` — first sentence of each claim, grouped by source; no LLM call
- ``llm``        — an abstractive summary written by the ``compressor`` role

Every call returns a ``CompressionResult`` with token counts for the raw and
compressed form, so the workflow can report tokens saved per report and the
eval can weigh that against quality.
"""

from __future__ import annotations

import logging
import re
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

logger = logging.getLogger(__name__)

_SENTENCE_END = re.compile(r"(?<=[.!?])\s")


@dataclass
class CompressionResult:
    text: str
    method: str
    raw_tokens: int
    compressed_tokens: int

    @property
    def saved_tokens(self) -> int:
        return max(0, self.raw_tokens - self.compressed_tokens)


@lru_cache(maxsize=1)
def _encoder():  # type: ignore[no-untyped-def]
    try:
        import tiktoken  # noqa: PLC0415

        return tiktoken.get_encoding("cl100k_base")
    except Exception as exc:  # pragma: no cover - offline without the BPE file
        logger.warning("tiktoken unavailable (%s); estimating tokens as chars/4.", exc)
        return None


def count_tokens(text: str) -> int:
    """Approximate token count (cl100k_base; providers differ by a few %)."""
    enc = _encoder()
    return len(enc.encode(text)) if enc is not None else max(1, len(text) // 4)


def format_findings_raw(findings: list[dict[str, Any]]) -> str:
    """The uncompressed representation (what was passed forward before)."""
    lines = []
    for i, f in enumerate(findings, start=1):
        lines.append(
            f"[{i}] {'✓' if f.get('verified', True) else '✗'} "
            f"confidence={float(f.get('confidence', 0.7)):.2f} "
            f"relevance={float(f.get('relevance_score', 0.0)):.2f} — {f.get('source_url', '')}\n"
            f"  {f.get('text', '')}\n"
            f"  Note: {f.get('verification_note', '')}"
        )
    return "\n\n".join(lines)


def _extractive(findings: list[dict[str, Any]], max_chars: int = 220) -> str:
    by_source: OrderedDict[str, list[str]] = OrderedDict()
    seen: set[str] = set()
    for f in sorted(findings, key=lambda x: float(x.get("relevance_score", 0)), reverse=True):
        text = str(f.get("text", "")).strip()
        first = _SENTENCE_END.split(text, maxsplit=1)[0][:max_chars]
        key = first.lower()
        if not first or key in seen:
            continue
        seen.add(key)
        by_source.setdefault(str(f.get("source_url", "")), []).append(first)
    lines = []
    for url, claims in by_source.items():
        lines.append(f"- {' '.join(claims)} ({url})")
    return "\n".join(lines)


async def compress_findings(
    findings: list[dict[str, Any]], method: str = "extractive", *, max_words: int = 350
) -> CompressionResult:
    """Compress earlier findings; falls back to extractive if the LLM call fails."""
    raw = format_findings_raw(findings)
    raw_tokens = count_tokens(raw)
    if not findings or method == "off":
        return CompressionResult(
            text=raw, method="off", raw_tokens=raw_tokens, compressed_tokens=raw_tokens
        )

    text = ""
    used = method
    if method == "llm":
        try:
            text = await _llm_summary(findings, max_words)
        except Exception as exc:
            logger.warning("LLM compression failed; using extractive. error=%s", exc)
            used = "extractive"
    if not text:
        text = _extractive(findings)
        used = "extractive"

    return CompressionResult(
        text=text, method=used, raw_tokens=raw_tokens, compressed_tokens=count_tokens(text)
    )


async def _llm_summary(findings: list[dict[str, Any]], max_words: int) -> str:
    from app.agents.base import ainvoke_with_retry, message_text  # noqa: PLC0415
    from app.llm.registry import get_model_for_role  # noqa: PLC0415
    from app.prompts import get_prompt  # noqa: PLC0415

    listing = "\n".join(
        f"[{i}] {f.get('text', '')} ({f.get('source_url', '')})"
        for i, f in enumerate(findings, start=1)
    )
    response = await ainvoke_with_retry(
        get_model_for_role("compressor"),
        [
            {
                "role": "system",
                "content": get_prompt("context/compressor").render(max_words=max_words),
            },
            {"role": "human", "content": listing},
        ],
    )
    return message_text(response)
