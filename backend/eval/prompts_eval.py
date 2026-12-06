"""
Prompt and context-engineering evaluation.

Suite A — prompt versions (A/B)
-------------------------------
``run_prompt_eval`` takes a list of variants, each a ``{prompt name: version}``
mapping, pins them through ``PROMPT_VERSIONS`` and runs the benchmark queries
through the full pipeline.  Each report is scored by the independent judge and
recorded with tokens, cost and latency, so a prompt change is accepted on
evidence rather than taste.  Running it on every prompt change is the intended
workflow; ``prompt_fingerprint`` ties each result to exact prompt text.

Suite B — context compression
-----------------------------
``run_context_eval`` runs the same queries under each compression method
(``off`` / ``extractive`` / ``llm``).  To make the comparison meaningful the
quality gate is forced open (``MIN_QUALITY_SCORE=0.99``) so the pipeline
always performs a second iteration — compression only matters once earlier
findings have to be carried forward.

It reports, per method: tokens the critic and planner would have received raw
versus what they actually received (from ``context_stats``), total run tokens
and cost, and the judge score — so tokens saved can be weighed against any
quality lost.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from app.prompts import active_prompts, load_registry, prompt_fingerprint
from eval.common import (
    load_queries,
    mean,
    patch_settings,
    run_workflow,
    summarise_usage,
    write_json,
)
from eval.judge import score_report

logger = logging.getLogger(__name__)

COMPRESSION_METHODS = ("off", "extractive", "llm")


async def _run_arm(label: str, queries: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for q in queries:
        try:
            output = await run_workflow(q["query"], mode=mode)
            score = await score_report(
                q["query"], output.report.model_dump(), len(output.citations)
            )
            context_raw = sum(s["raw_tokens"] for s in output.context_stats)
            context_sent = sum(s["sent_tokens"] for s in output.context_stats)
            check = output.citation_check or {}
            rows.append(
                {
                    "id": q["id"],
                    "quality": score.overall,
                    "factual_coverage": score.factual_coverage,
                    "citation_groundedness": score.citation_groundedness,
                    "coherence": score.coherence,
                    "gap_closure": score.gap_closure,
                    "word_count": output.report.word_count,
                    "citations": len(output.citations),
                    "iterations": output.iterations_completed,
                    "unsupported_rate": check.get("unsupported_rate"),
                    "context_raw_tokens": context_raw,
                    "context_sent_tokens": context_sent,
                    "context_saved_tokens": max(0, context_raw - context_sent),
                    **summarise_usage(output.usage),
                }
            )
            logger.info(
                "Eval[%s][%s]: judge=%.2f tokens=%d",
                label,
                q["id"],
                score.overall,
                rows[-1]["input_tokens"],
            )
        except Exception as exc:
            logger.error("Eval[%s][%s] failed: %s", label, q["id"], exc)
            rows.append({"id": q["id"], "error": str(exc)})

    done = [r for r in rows if "error" not in r]
    return {
        "label": label,
        "runs": len(rows),
        "completed": len(done),
        "quality": mean([r["quality"] for r in done]),
        "citation_groundedness": mean([r["citation_groundedness"] for r in done]),
        "unsupported_rate": mean(
            [r["unsupported_rate"] for r in done if r.get("unsupported_rate") is not None]
        ),
        "input_tokens": int(mean([r["input_tokens"] for r in done])),
        "output_tokens": int(mean([r["output_tokens"] for r in done])),
        "context_raw_tokens": int(mean([r["context_raw_tokens"] for r in done])),
        "context_sent_tokens": int(mean([r["context_sent_tokens"] for r in done])),
        "context_saved_tokens": int(mean([r["context_saved_tokens"] for r in done])),
        "cost_usd": mean([r["cost_usd"] for r in done if r.get("cost_usd") is not None]),
        "wall_seconds": mean([r["wall_seconds"] for r in done]),
        "word_count": int(mean([r["word_count"] for r in done])),
        "iterations": mean([r["iterations"] for r in done]),
        "runs_detail": rows,
    }


async def run_prompt_eval(
    variants: list[dict[str, str]],
    *,
    limit: int | None = 3,
    mode: str = "general",
    output_path: str | None = None,
) -> dict[str, Any]:
    """A/B prompt versions through the full pipeline."""
    queries = load_queries(limit)
    report: dict[str, Any] = {
        "suite": "prompt_versions",
        "timestamp": datetime.now(UTC).isoformat(),
        "registry_defaults": load_registry(),
        "queries": [q["id"] for q in queries],
        "arms": [],
    }
    for variant in variants:
        label = ", ".join(f"{k}@{v}" for k, v in variant.items()) or "registry defaults"
        with patch_settings(prompt_versions=variant):
            logger.info("Eval: prompt variant %s", label)
            arm = await _run_arm(label, queries, mode)
            arm["prompt_versions"] = active_prompts()
            arm["prompt_fingerprint"] = prompt_fingerprint()
        report["arms"].append(arm)
        if output_path:
            write_json(report, output_path)

    if len(report["arms"]) >= 2:
        base, *rest = report["arms"]
        report["comparisons"] = [
            {
                "variant": arm["label"],
                "vs": base["label"],
                "quality_delta": round(arm["quality"] - base["quality"], 4),
                "token_delta": arm["input_tokens"] - base["input_tokens"],
                "cost_delta": round((arm["cost_usd"] or 0) - (base["cost_usd"] or 0), 6),
            }
            for arm in rest
        ]
    if output_path:
        write_json(report, output_path)
    return report


async def run_context_eval(
    *,
    methods: tuple[str, ...] = COMPRESSION_METHODS,
    limit: int | None = 3,
    mode: str = "general",
    force_iterations: int = 2,
    output_path: str | None = None,
) -> dict[str, Any]:
    """Compare context-compression methods: tokens saved vs quality kept."""
    queries = load_queries(limit)
    report: dict[str, Any] = {
        "suite": "context_compression",
        "timestamp": datetime.now(UTC).isoformat(),
        "queries": [q["id"] for q in queries],
        "forced_iterations": force_iterations,
        "arms": [],
    }
    for method in methods:
        # Force a loop so earlier findings actually have to be carried forward.
        with patch_settings(
            context_compression=method, max_iterations=force_iterations, min_quality_score=0.99
        ):
            logger.info("Eval: compression=%s", method)
            report["arms"].append(await _run_arm(f"compression={method}", queries, mode))
        if output_path:
            write_json(report, output_path)

    arms = {a["label"]: a for a in report["arms"]}
    base = arms.get("compression=off")
    if base:
        report["comparisons"] = [
            {
                "method": a["label"],
                "tokens_vs_off": a["input_tokens"] - base["input_tokens"],
                "tokens_saved_pct": (
                    round(1 - a["input_tokens"] / base["input_tokens"], 4)
                    if base["input_tokens"]
                    else None
                ),
                "quality_delta": round(a["quality"] - base["quality"], 4),
                "cost_delta": round((a["cost_usd"] or 0) - (base["cost_usd"] or 0), 6),
            }
            for a in report["arms"]
            if a["label"] != base["label"]
        ]
    if output_path:
        write_json(report, output_path)
    return report


def format_table(report: dict[str, Any]) -> str:
    header = f"{'arm':<40}{'judge':>7}{'in tok':>9}{'ctx sent':>10}{'cost':>10}{'secs':>8}"
    lines = [f"{report['suite']}", header, "-" * len(header)]
    for arm in report["arms"]:
        cost = f"${arm['cost_usd']:.4f}" if arm["cost_usd"] else "n/a"
        lines.append(
            f"{arm['label'][:39]:<40}{arm['quality']:>7.2f}{arm['input_tokens']:>9}"
            f"{arm['context_sent_tokens']:>10}{cost:>10}{arm['wall_seconds']:>8.0f}"
        )
    for comparison in report.get("comparisons", []):
        if "tokens_saved_pct" in comparison:
            saved = comparison["tokens_saved_pct"]
            lines.append(
                f"\n{comparison['method']}: {saved:+.1%} prompt tokens vs off, "
                f"quality {comparison['quality_delta']:+.2f}, cost {comparison['cost_delta']:+.4f} USD"
            )
        else:
            lines.append(
                f"\n{comparison['variant']} vs {comparison['vs']}: quality "
                f"{comparison['quality_delta']:+.2f}, tokens {comparison['token_delta']:+d}, "
                f"cost {comparison['cost_delta']:+.4f} USD"
            )
    return "\n".join(lines)
