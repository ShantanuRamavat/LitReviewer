"""
Model comparison: quality, cost and latency per model, per role.

Two benchmarks, because the two kinds of job have different requirements:

``plan`` (cheap, fast, many calls)
    Each candidate model generates a research plan for every benchmark query.
    Scored by an independent judge on coverage, specificity and
    non-redundancy, plus measured cost and latency.

``report`` (expensive, quality-critical)
    Each candidate runs the full pipeline as the *writer* (every other role
    stays on the default), and the finished report is scored by the existing
    report judge.  Cost, latency, word count, citation count and — when the
    citation guardrail is on — the unsupported-claim rate are recorded.

``recommend`` then picks, for each benchmark, the cheapest model whose quality
is within ``tolerance`` of the best observed quality, which is the data behind
a routing table such as "cheap model writes queries, strong model writes the
report".
"""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from app.agents.base import ainvoke_with_retry
from app.agents.research.schemas import ResearchPlan
from app.llm.pricing import model_price
from app.llm.registry import parse_spec
from app.observability.usage import track_usage
from app.prompts import get_prompt, prompt_fingerprint
from eval.common import load_queries, mean, patch_settings, run_workflow, summarise_usage
from eval.judge import score_report

logger = logging.getLogger(__name__)


class PlanJudgement(BaseModel):
    coverage: int = Field(
        ge=1, le=5, description="Do the queries cover the topic's main dimensions?"
    )
    specificity: int = Field(
        ge=1, le=5, description="Are they specific and searchable rather than vague?"
    )
    non_redundancy: int = Field(ge=1, le=5, description="Are they distinct from each other?")
    reasoning: str = ""

    @property
    def overall(self) -> float:
        return round((self.coverage + self.specificity + self.non_redundancy) / 3, 3)


_PLAN_JUDGE_SYSTEM = """\
You grade search-query plans for academic literature reviews. Score strictly, 1–5 per dimension:
coverage (do the queries together cover the topic's main dimensions — methods, surveys, limitations, applications),
specificity (specific searchable phrasings, not vague one-word topics),
non_redundancy (each query targets something the others do not).
"""


async def _judge_plan(query: str, queries: list[str]) -> PlanJudgement:
    from app.llm import LLMMessage, get_llm_client  # noqa: PLC0415

    listing = "\n".join(f"- {q}" for q in queries)
    return await get_llm_client().complete_structured(
        messages=[
            LLMMessage(
                role="human", content=f"Research topic: {query}\n\nPlanned queries:\n{listing}"
            )
        ],
        schema=PlanJudgement,
        system_prompt=_PLAN_JUDGE_SYSTEM,
    )


async def benchmark_plan(model_spec: str, queries: list[dict[str, Any]]) -> dict[str, Any]:
    """Run the planner role on every query with ``model_spec`` and score it."""
    from app.llm.registry import get_model_for_role  # noqa: PLC0415

    year = datetime.now(UTC).year
    prompt = get_prompt("research/planner")
    system = prompt.render(current_year=year, last_year=year - 1)

    rows: list[dict[str, Any]] = []
    with patch_settings(model_planner=model_spec):
        model = get_model_for_role("planner").with_structured_output(ResearchPlan)
        for q in queries:
            start = time.monotonic()
            try:
                with track_usage(f"plan:{q['id']}") as recorder:
                    plan: ResearchPlan = await ainvoke_with_retry(
                        model,
                        [
                            {"role": "system", "content": system},
                            {"role": "human", "content": f"Research query: {q['query']}"},
                        ],
                    )
                latency = time.monotonic() - start
                judgement = await _judge_plan(q["query"], plan.queries)
                rows.append(
                    {
                        "id": q["id"],
                        "queries": plan.queries,
                        "num_queries": len(plan.queries),
                        "quality": judgement.overall,
                        "coverage": judgement.coverage,
                        "specificity": judgement.specificity,
                        "non_redundancy": judgement.non_redundancy,
                        "latency_s": round(latency, 3),
                        **summarise_usage(recorder.summary()),
                    }
                )
                logger.info(
                    "Eval[plan/%s][%s]: quality=%.2f %.1fs",
                    model_spec,
                    q["id"],
                    judgement.overall,
                    latency,
                )
            except Exception as exc:
                logger.error("Eval[plan/%s][%s] failed: %s", model_spec, q["id"], exc)
                rows.append({"id": q["id"], "error": str(exc)})

    return _aggregate("plan", model_spec, rows)


async def benchmark_report(
    model_spec: str, queries: list[dict[str, Any]], *, mode: str = "general"
) -> dict[str, Any]:
    """Run the full pipeline with ``model_spec`` as the writer and judge the report."""
    rows: list[dict[str, Any]] = []
    with patch_settings(model_writer=model_spec):
        for q in queries:
            start = time.monotonic()
            try:
                output = await run_workflow(q["query"], mode=mode)
                score = await score_report(
                    q["query"], output.report.model_dump(), len(output.citations)
                )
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
                        "unsupported_rate": check.get("unsupported_rate"),
                        "latency_s": round(time.monotonic() - start, 3),
                        **summarise_usage(output.usage),
                    }
                )
                logger.info("Eval[report/%s][%s]: judge=%.2f", model_spec, q["id"], score.overall)
            except Exception as exc:
                logger.error("Eval[report/%s][%s] failed: %s", model_spec, q["id"], exc)
                rows.append({"id": q["id"], "error": str(exc)})

    return _aggregate("report", model_spec, rows)


def _aggregate(benchmark: str, model_spec: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    done = [r for r in rows if "error" not in r]
    spec = parse_spec(model_spec)
    costs = [r["cost_usd"] for r in done if r.get("cost_usd") is not None]
    return {
        "benchmark": benchmark,
        "model": str(spec),
        "price_per_1m": model_price(spec.provider, spec.model),
        "runs": len(rows),
        "completed": len(done),
        "failed": len(rows) - len(done),
        "quality": mean([r["quality"] for r in done]),
        "latency_s": mean([r["latency_s"] for r in done]),
        "cost_usd": round(sum(costs) / len(costs), 6) if costs else None,
        "input_tokens": int(mean([r["input_tokens"] for r in done])),
        "output_tokens": int(mean([r["output_tokens"] for r in done])),
        "unsupported_rate": mean(
            [r["unsupported_rate"] for r in done if r.get("unsupported_rate") is not None]
        )
        if benchmark == "report"
        else None,
        "runs_detail": rows,
    }


def recommend(results: list[dict[str, Any]], tolerance: float = 0.15) -> dict[str, Any]:
    """Cheapest model within ``tolerance`` of the best quality, per benchmark."""
    recommendations: dict[str, Any] = {}
    for benchmark in sorted({r["benchmark"] for r in results}):
        rows = [r for r in results if r["benchmark"] == benchmark and r["completed"]]
        if not rows:
            continue
        best = max(rows, key=lambda r: r["quality"])
        affordable = [
            r
            for r in rows
            if r["quality"] >= best["quality"] - tolerance and r["cost_usd"] is not None
        ]
        pick = min(affordable, key=lambda r: r["cost_usd"]) if affordable else best
        recommendations[benchmark] = {
            "recommended": pick["model"],
            "quality": pick["quality"],
            "cost_usd": pick["cost_usd"],
            "latency_s": pick["latency_s"],
            "best_quality_model": best["model"],
            "best_quality": best["quality"],
            "quality_given_up": round(best["quality"] - pick["quality"], 4),
            "cost_saving_vs_best": (
                round(best["cost_usd"] - pick["cost_usd"], 6)
                if best["cost_usd"] is not None and pick["cost_usd"] is not None
                else None
            ),
            "tolerance": tolerance,
        }
    return recommendations


async def run_model_eval(
    models: list[str],
    *,
    benchmarks: list[str],
    limit: int | None = 3,
    mode: str = "general",
    tolerance: float = 0.15,
    output_path: str | None = None,
) -> dict[str, Any]:
    from eval.common import write_json  # noqa: PLC0415

    queries = load_queries(limit)
    report: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "models": models,
        "benchmarks": benchmarks,
        "queries": [q["id"] for q in queries],
        "prompt_fingerprint": prompt_fingerprint(),
        "results": [],
    }
    for benchmark in benchmarks:
        runner = benchmark_plan if benchmark == "plan" else benchmark_report
        for model_spec in models:
            logger.info("Eval: %s benchmark on %s.", benchmark, model_spec)
            kwargs = {"mode": mode} if benchmark == "report" else {}
            report["results"].append(await runner(model_spec, queries, **kwargs))  # type: ignore[operator]
            if output_path:
                write_json(report, output_path)

    report["recommendations"] = recommend(report["results"], tolerance)
    if output_path:
        write_json(report, output_path)
    return report


def format_table(report: dict[str, Any]) -> str:
    header = f"{'benchmark':<10}{'model':<34}{'quality':>9}{'cost/run':>11}{'latency':>10}{'in/out tok':>14}"
    lines = [header, "-" * len(header)]
    for row in report["results"]:
        cost = f"${row['cost_usd']:.4f}" if row["cost_usd"] is not None else "n/a"
        tokens = "{}/{}".format(row["input_tokens"], row["output_tokens"])
        lines.append(
            f"{row['benchmark']:<10}{row['model']:<34}{row['quality']:>9.2f}{cost:>11}"
            f"{row['latency_s']:>9.1f}s{tokens:>14}"
        )
    lines.append("")
    for benchmark, rec in report.get("recommendations", {}).items():
        saving = (
            f"saves ${rec['cost_saving_vs_best']:.4f}/run"
            if rec["cost_saving_vs_best"]
            else "cheapest"
        )
        lines.append(
            f"{benchmark}: use {rec['recommended']} (quality {rec['quality']:.2f} vs best "
            f"{rec['best_quality']:.2f} on {rec['best_quality_model']}, {saving})"
        )
    return "\n".join(lines)
