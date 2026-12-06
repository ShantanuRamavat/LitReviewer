"""
Citation checker: does each cited source actually support the claim?

1. ``extract_claims`` splits every report section into sentences and keeps
   those carrying inline citations — ``[3]``, ``[2, 5]``, ``[2][5]``, ``[2–4]``.
2. Each claim is paired with the text of the source(s) it cites (the raw
   snippets the research agent retrieved — not the model's paraphrase).
3. A verifier labels each pair ``supported`` / ``partial`` / ``unsupported``:
   - ``llm`` — the ``citation_judge`` role, batched 8 claims per call.
   - ``nli`` — a local NLI cross-encoder (premise = source window,
     hypothesis = claim); no API cost, deterministic.
   Claims whose citation number has no stored source text are
   ``unverifiable`` and excluded from the rate.
4. ``unsupported_rate = unsupported / (supported + partial + unsupported)``.

As a guardrail (``CITATION_GUARDRAIL_ACTION``):
- ``flag``   — the verdicts are returned with the report (UI highlights them).
- ``remove`` — unsupported sentences are also deleted from the report text.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

Verdict = Literal["supported", "partial", "unsupported", "unverifiable"]

_CITATION = re.compile(r"\[(\d+(?:\s*(?:[,;]|[-–—])\s*\d+)*)\]")
# Some models (Groq's gpt-oss among them) emit OpenAI-style citation markers
# such as 【1†L1-L4】 or 【2】 instead of [1]. Left as-is they are invisible to
# the citation checker and render as noise in the UI, so every citation-bearing
# text is normalised to [n] first.
_ALT_CITATION = re.compile(r"【\s*(\d+)\s*(?:†[^】]*)?】")
_SENTENCE = re.compile(r"(?<=[.!?])(?:\s*\[[\d,;\s–—-]+\])*\s+(?=[A-Z(\"'])")
_BATCH = 8
_SOURCE_CHARS = 1500


@dataclass
class Claim:
    id: int
    section: str
    sentence: str
    citations: list[int]


@dataclass
class ClaimVerdict:
    id: int
    section: str
    sentence: str
    citations: list[int]
    verdict: Verdict
    reason: str = ""
    score: float | None = None  # NLI entailment probability, when method == "nli"


@dataclass
class CitationCheckResult:
    method: str
    total_claims: int = 0
    supported: int = 0
    partial: int = 0
    unsupported: int = 0
    unverifiable: int = 0
    removed_sentences: int = 0
    claims: list[ClaimVerdict] = field(default_factory=list)

    @property
    def checked(self) -> int:
        return self.supported + self.partial + self.unsupported

    @property
    def unsupported_rate(self) -> float:
        return round(self.unsupported / self.checked, 4) if self.checked else 0.0

    @property
    def partial_rate(self) -> float:
        return round(self.partial / self.checked, 4) if self.checked else 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["checked"] = self.checked
        d["unsupported_rate"] = self.unsupported_rate
        d["partial_rate"] = self.partial_rate
        return d


# ---------------------------------------------------------------------------
# Claim extraction
# ---------------------------------------------------------------------------


def _parse_numbers(group: str) -> list[int]:
    nums: list[int] = []
    for part in re.split(r"\s*[,;]\s*", group):
        rng = re.split(r"\s*[-–—]\s*", part)
        if len(rng) == 2 and rng[0].isdigit() and rng[1].isdigit():
            a, b = int(rng[0]), int(rng[1])
            if 0 < b - a <= 20:
                nums.extend(range(a, b + 1))
                continue
        nums.extend(int(x) for x in rng if x.isdigit())
    return nums


def normalise_citation_markers(text: str) -> str:
    """Rewrite provider-specific citation markers to the canonical ``[n]`` form."""
    return _ALT_CITATION.sub(lambda m: f"[{m.group(1)}]", text)


def report_sections(report: dict[str, Any]) -> list[tuple[str, str]]:
    """(section name, text) pairs that may contain citations."""
    sections = [
        (s.get("heading", "Body"), s.get("body", "")) for s in report.get("body_sections", [])
    ]
    sections.append(("Synthesis", report.get("synthesis", "")))
    for key, value in (report.get("phd_annotations") or {}).items():
        sections.append((key, str(value)))
    return [(name, text) for name, text in sections if text]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text) if s.strip()]


def extract_claims(report: dict[str, Any]) -> list[Claim]:
    claims: list[Claim] = []
    for section, raw_text in report_sections(report):
        for sentence in split_sentences(normalise_citation_markers(raw_text)):
            nums: list[int] = []
            for group in _CITATION.findall(sentence):
                nums.extend(_parse_numbers(group))
            if nums:
                claims.append(Claim(len(claims), section, sentence, sorted(set(nums))))
    return claims


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


class _JudgeItem(BaseModel):
    id: int
    verdict: Literal["supported", "partial", "unsupported"]
    reason: str = Field(default="", description="Under 20 words.")


class _JudgeBatch(BaseModel):
    verdicts: list[_JudgeItem]


def _source_block(claim: Claim, number_to_text: dict[int, str]) -> str:
    from app.guardrails.sanitize import wrap_untrusted  # noqa: PLC0415

    parts = [
        wrap_untrusted(number_to_text[n][:_SOURCE_CHARS], f"citation-{n}", n)
        for n in claim.citations
        if n in number_to_text
    ]
    return "\n".join(parts)


async def _judge_llm(
    claims: list[Claim], number_to_text: dict[int, str]
) -> dict[int, tuple[Verdict, str, float | None]]:
    from app.agents.base import ainvoke_with_retry  # noqa: PLC0415
    from app.llm.registry import structured_model  # noqa: PLC0415
    from app.prompts import get_prompt  # noqa: PLC0415

    model = structured_model("citation_judge", _JudgeBatch)
    system = get_prompt("guardrails/citation_judge").text
    semaphore = asyncio.Semaphore(4)

    async def _batch(batch: list[Claim]) -> list[_JudgeItem]:
        body = "\n\n".join(
            f"### Item {c.id}\nCLAIM: {c.sentence}\nSOURCE:\n{_source_block(c, number_to_text)}"
            for c in batch
        )
        async with semaphore:
            result: _JudgeBatch = await ainvoke_with_retry(
                model, [{"role": "system", "content": system}, {"role": "human", "content": body}]
            )
        return result.verdicts

    batches = [claims[i : i + _BATCH] for i in range(0, len(claims), _BATCH)]
    results = await asyncio.gather(*[_batch(b) for b in batches], return_exceptions=True)
    out: dict[int, tuple[Verdict, str, float | None]] = {}
    for res in results:
        if isinstance(res, BaseException):
            logger.warning("Citation judge batch failed: %s", res)
            continue
        for item in res:
            out[item.id] = (item.verdict, item.reason, None)
    return out


_nli_model: Any = None


async def _judge_nli(
    claims: list[Claim], number_to_text: dict[int, str]
) -> dict[int, tuple[Verdict, str, float | None]]:
    """Max entailment probability over 1200-char windows of each cited source."""
    import numpy as np  # noqa: PLC0415
    from sentence_transformers import CrossEncoder  # noqa: PLC0415

    from app.config import get_settings  # noqa: PLC0415

    global _nli_model
    loop = asyncio.get_running_loop()
    if _nli_model is None:
        name = get_settings().nli_model
        _nli_model = await loop.run_in_executor(None, lambda: CrossEncoder(name, max_length=512))
    labels = [str(v).lower() for v in _nli_model.model.config.id2label.values()]
    ent_idx = next(i for i, lab in enumerate(labels) if "entail" in lab)
    con_idx = next(i for i, lab in enumerate(labels) if "contra" in lab)

    pairs: list[tuple[str, str]] = []
    owners: list[int] = []
    for c in claims:
        for n in c.citations:
            text = number_to_text.get(n, "")
            for start in range(0, max(len(text), 1), 1000):
                window = text[start : start + 1200]
                if window:
                    pairs.append((window, c.sentence))
                    owners.append(c.id)

    out: dict[int, tuple[Verdict, str, float | None]] = {}
    if not pairs:
        return out
    logits = await loop.run_in_executor(
        None, lambda: _nli_model.predict(pairs, batch_size=16, show_progress_bar=False)
    )
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = probs / probs.sum(axis=1, keepdims=True)

    best: dict[int, tuple[float, float]] = {}
    for owner, p in zip(owners, probs, strict=True):
        ent, con = float(p[ent_idx]), float(p[con_idx])
        if owner not in best or ent > best[owner][0]:
            best[owner] = (ent, con)
    for cid, (ent, con) in best.items():
        if ent >= 0.5:
            out[cid] = ("supported", f"entailment {ent:.2f}", ent)
        elif ent >= 0.2:
            out[cid] = ("partial", f"weak entailment {ent:.2f}", ent)
        else:
            reason = f"contradiction {con:.2f}" if con >= 0.5 else f"not entailed ({ent:.2f})"
            out[cid] = ("unsupported", reason, ent)
    return out


async def check_citations(
    report: dict[str, Any],
    citations: list[dict[str, Any]],
    sources: dict[str, str],
    *,
    method: str = "llm",
) -> CitationCheckResult:
    """Verify every cited claim in ``report`` against its source text."""
    url_by_number = {int(c["number"]): str(c["source_url"]) for c in citations}
    known = {u.rstrip("/"): t for u, t in sources.items()}
    number_to_text = {
        n: known[url.rstrip("/")] for n, url in url_by_number.items() if known.get(url.rstrip("/"))
    }

    claims = extract_claims(report)
    result = CitationCheckResult(method=method, total_claims=len(claims))
    checkable = [c for c in claims if any(n in number_to_text for n in c.citations)]

    judge = _judge_nli if method == "nli" else _judge_llm
    verdicts = await judge(checkable, number_to_text) if checkable else {}

    for c in claims:
        if c.id in verdicts:
            verdict, reason, score = verdicts[c.id]
        elif c in checkable:
            verdict, reason, score = "unverifiable", "verifier returned no verdict", None
        else:
            verdict, reason, score = (
                "unverifiable",
                "no stored source text for cited number(s)",
                None,
            )
        result.claims.append(
            ClaimVerdict(c.id, c.section, c.sentence, c.citations, verdict, reason, score)
        )
        setattr(result, verdict, getattr(result, verdict) + 1)

    logger.info(
        "Citation check complete.",
        extra={
            "method": method,
            "claims": result.total_claims,
            "unsupported_rate": result.unsupported_rate,
            "unverifiable": result.unverifiable,
        },
    )
    return result


def remove_unsupported(report: dict[str, Any], result: CitationCheckResult) -> dict[str, Any]:
    """Return a copy of ``report`` with unsupported sentences deleted."""
    bad = {v.sentence for v in result.claims if v.verdict == "unsupported"}
    if not bad:
        return report

    def _clean(text: str) -> str:
        # Delete in place so paragraph breaks survive.
        for sentence in bad:
            text = text.replace(sentence, "")
        return re.sub(r"[ \t]{2,}", " ", text).strip()

    new = dict(report)
    new["body_sections"] = [
        {**s, "body": _clean(s.get("body", ""))} for s in report.get("body_sections", [])
    ]
    new["synthesis"] = _clean(report.get("synthesis", ""))
    if report.get("phd_annotations"):
        new["phd_annotations"] = {k: _clean(str(v)) for k, v in report["phd_annotations"].items()}
    result.removed_sentences = len(bad)
    return new
