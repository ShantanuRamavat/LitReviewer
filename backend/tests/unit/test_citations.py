"""Citation-checker tests: claim extraction, rate maths, and removal."""

from __future__ import annotations

import pytest

from app.guardrails.citations import (
    CitationCheckResult,
    ClaimVerdict,
    check_citations,
    extract_claims,
    remove_unsupported,
)

REPORT = {
    "title": "A Review",
    "introduction": "No citations belong here.",
    "body_sections": [
        {
            "heading": "Methods",
            "body": (
                "Transformers use self-attention [1]. "
                "Attention cost grows quadratically with sequence length [2, 3]. "
                "This sentence has no citation. "
                "Several studies agree [4][5]. "
                "A range is cited here [6-8]."
            ),
            "citation_numbers": [1, 2, 3, 4, 5],
        }
    ],
    "synthesis": "Taken together the literature converges [1].",
    "conclusion": "No citations here either.",
}


def test_extract_claims_only_keeps_cited_sentences() -> None:
    claims = extract_claims(REPORT)
    sentences = [c.sentence for c in claims]
    assert all("[" in s for s in sentences)
    assert not any("no citation" in s for s in sentences)
    # Introduction and conclusion are excluded by design (they carry no citations).
    assert not any("No citations" in s for s in sentences)


def test_extract_claims_parses_citation_formats() -> None:
    def citations_for(prefix: str) -> list[int]:
        return next(c.citations for c in extract_claims(REPORT) if c.sentence.startswith(prefix))

    assert citations_for("Transformers use") == [1]
    assert citations_for("Attention cost grows") == [2, 3]
    assert citations_for("Several studies agree") == [4, 5]
    assert citations_for("A range is cited") == [6, 7, 8]


def test_synthesis_section_is_checked() -> None:
    assert any(c.section == "Synthesis" for c in extract_claims(REPORT))


def test_phd_annotations_are_checked() -> None:
    report = {**REPORT, "phd_annotations": {"novelty_assessment": "The work is novel [9]."}}
    assert any(c.citations == [9] for c in extract_claims(report))


def test_rates_exclude_unverifiable() -> None:
    result = CitationCheckResult(
        method="llm", total_claims=10, supported=6, partial=1, unsupported=1, unverifiable=2
    )
    assert result.checked == 8
    assert result.unsupported_rate == pytest.approx(0.125)
    assert result.partial_rate == pytest.approx(0.125)


def test_rate_is_zero_when_nothing_checked() -> None:
    assert CitationCheckResult(method="llm", unverifiable=3).unsupported_rate == 0.0


def test_remove_unsupported_keeps_other_sentences_and_paragraphs() -> None:
    report = {
        "body_sections": [
            {"heading": "S", "body": "Good claim [1].\n\nBad claim [2]. Another good one [3]."}
        ],
        "synthesis": "",
        "conclusion": "",
    }
    result = CitationCheckResult(method="llm")
    result.claims = [ClaimVerdict(0, "S", "Bad claim [2].", [2], "unsupported", "not in source")]
    cleaned = remove_unsupported(report, result)
    body = cleaned["body_sections"][0]["body"]
    assert "Bad claim" not in body
    assert "Good claim [1]." in body
    assert "Another good one [3]." in body
    assert "\n\n" in body  # paragraph break survives
    assert result.removed_sentences == 1
    # The original report is not mutated.
    assert "Bad claim" in report["body_sections"][0]["body"]


@pytest.mark.asyncio
async def test_claims_without_stored_source_are_unverifiable() -> None:
    result = await check_citations(
        {
            "body_sections": [{"heading": "S", "body": "A claim [1]."}],
            "synthesis": "",
            "conclusion": "",
        },
        citations=[{"number": 1, "source_url": "https://a.example"}],
        sources={},  # nothing stored
        method="llm",
    )
    assert result.total_claims == 1
    assert result.unverifiable == 1
    assert result.checked == 0
    assert result.unsupported_rate == 0.0


@pytest.mark.asyncio
async def test_nli_verifier_labels_entailment_and_contradiction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The NLI path is exercised with a stub cross-encoder (no model download)."""
    import numpy as np

    import app.guardrails.citations as mod

    class _Config:
        id2label = {0: "contradiction", 1: "neutral", 2: "entailment"}

    class _Stub:
        model = type("M", (), {"config": _Config()})()

        def predict(self, pairs, **kwargs):  # noqa: ANN001, ANN003
            rows = []
            for premise, hypothesis in pairs:
                if "quadratic" in hypothesis and "quadratic" in premise:
                    rows.append([0.0, 0.5, 5.0])  # entailed
                else:
                    rows.append([5.0, 0.5, 0.0])  # contradicted
            return np.array(rows)

    monkeypatch.setattr(mod, "_nli_model", _Stub())
    report = {
        "body_sections": [
            {
                "heading": "S",
                "body": "Attention is quadratic in sequence length [1]. Attention is linear [1].",
            }
        ],
        "synthesis": "",
        "conclusion": "",
    }
    result = await check_citations(
        report,
        citations=[{"number": 1, "source_url": "https://a.example"}],
        sources={"https://a.example": "Self-attention has quadratic cost in the sequence length."},
        method="nli",
    )
    verdicts = {v.sentence: v.verdict for v in result.claims}
    assert verdicts["Attention is quadratic in sequence length [1]."] == "supported"
    assert verdicts["Attention is linear [1]."] == "unsupported"
    assert result.unsupported_rate == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_llm_judge_batches_and_maps_verdicts(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.guardrails.citations as mod

    async def _fake_judge(claims, number_to_text):  # noqa: ANN001
        assert number_to_text  # source text was resolved by URL
        return {
            c.id: ("supported" if "quadratic" in c.sentence else "unsupported", "stub", None)
            for c in claims
        }

    monkeypatch.setattr(mod, "_judge_llm", _fake_judge)
    report = {
        "body_sections": [{"heading": "S", "body": "Cost is quadratic [1]. Cost is free [1]."}],
        "synthesis": "",
        "conclusion": "",
    }
    result = await check_citations(
        report,
        citations=[{"number": 1, "source_url": "https://a.example/"}],
        sources={
            "https://a.example": "Quadratic cost."
        },  # trailing-slash mismatch must still resolve
        method="llm",
    )
    assert result.supported == 1
    assert result.unsupported == 1
    assert result.unverifiable == 0


# ---- provider-specific citation markers ------------------------------------


def test_openai_style_markers_are_normalised() -> None:
    from app.guardrails.citations import normalise_citation_markers

    assert normalise_citation_markers("Willow suppressed errors【1†L1-L4】.") == "Willow suppressed errors[1]."
    assert normalise_citation_markers("Two sources【2】【5†L9】 agree.") == "Two sources[2][5] agree."
    assert normalise_citation_markers("Already canonical [3].") == "Already canonical [3]."
    assert normalise_citation_markers("No citations at all.") == "No citations at all."


def test_claims_with_alternative_markers_are_still_extracted() -> None:
    report = {
        "body_sections": [{"heading": "S", "body": "Willow went below threshold【1†L1-L4】."}],
        "synthesis": "",
        "conclusion": "",
    }
    claims = extract_claims(report)
    assert len(claims) == 1
    assert claims[0].citations == [1]
