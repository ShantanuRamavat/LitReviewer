"""
Cost and latency evaluation: what caching and memory actually save.

Three arms over the same queries:

``cold``    cache off, memory off — the baseline cost of a report.
``cached``  cache on, memory off — the same queries run a second time, so
            repeated Tavily searches and embeddings are served from cache.
``memory``  cache on, memory on — a *related but differently worded* query on
            the same topic, so the knowledge base answers part of the plan and
            fewer web searches are issued.

Reported per arm: dollars, tokens, tool calls, cache hits and wall seconds per
report, plus the headline reduction versus ``cold``.  Quality is also judged,
because a cost saving that costs quality is not a saving.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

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


def _paraphrase(query: str) -> str:
    """A differently worded query on the same topic (to exercise memory, not the cache)."""
    return (
        f"Summarise the current research consensus and open problems regarding: {query.rstrip('?')}"
    )


async def _arm(
    label: str, queries: list[str], ids: list[str], mode: str, judge: bool
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for qid, query in zip(ids, queries, strict=True):
        try:
            output = await run_workflow(query, mode=mode)
            row: dict[str, Any] = {
                "id": qid,
                "iterations": output.iterations_completed,
                "web_results": output.total_web_results,
                "rag_results": output.total_rag_results,
                "web_searches": sum(1 for t in output.tool_trace if t.get("tool") == "web_search"),
                "memory_covered": sum(1 for t in output.tool_trace if t.get("covered")),
                "word_count": output.report.word_count,
                **summarise_usage(output.usage),
            }
            if judge:
                score = await score_report(query, output.report.model_dump(), len(output.citations))
                row["quality"] = score.overall
            rows.append(row)
            logger.info(
                "Eval[%s][%s]: cost=%s secs=%.0f", label, qid, row["cost_usd"], row["wall_seconds"]
            )
        except Exception as exc:
            logger.error("Eval[%s][%s] failed: %s", label, qid, exc)
            rows.append({"id": qid, "error": str(exc)})

    done = [r for r in rows if "error" not in r]
    return {
        "label": label,
        "runs": len(rows),
        "completed": len(done),
        "cost_usd": mean([r["cost_usd"] for r in done if r.get("cost_usd") is not None]),
        "input_tokens": int(mean([r["input_tokens"] for r in done])),
        "output_tokens": int(mean([r["output_tokens"] for r in done])),
        "llm_calls": mean([r["llm_calls"] for r in done]),
        "tool_calls": mean([r["tool_calls"] for r in done]),
        "cache_hits": mean([r["cache_hits"] for r in done]),
        "web_searches": mean([r["web_searches"] for r in done]),
        "memory_covered": mean([r["memory_covered"] for r in done]),
        "wall_seconds": mean([r["wall_seconds"] for r in done]),
        "quality": mean([r["quality"] for r in done if "quality" in r]),
        "runs_detail": rows,
    }


async def run_cost_eval(
    *,
    limit: int | None = 2,
    mode: str = "general",
    judge: bool = True,
    output_path: str | None = None,
) -> dict[str, Any]:
    rows = load_queries(limit)
    ids = [q["id"] for q in rows]
    queries = [q["query"] for q in rows]

    report: dict[str, Any] = {
        "suite": "cost_latency",
        "timestamp": datetime.now(UTC).isoformat(),
        "queries": ids,
        "arms": [],
    }

    with patch_settings(cache_enabled=False, memory_enabled=False):
        report["arms"].append(await _arm("cold", queries, ids, mode, judge))
    if output_path:
        write_json(report, output_path)

    # Same queries again with the cache on: searches and embeddings are reused.
    with patch_settings(cache_enabled=True, memory_enabled=False):
        report["arms"].append(await _arm("cached", queries, ids, mode, judge))
    if output_path:
        write_json(report, output_path)

    # Related queries with memory on: part of the plan is answered from the knowledge base.
    with patch_settings(cache_enabled=True, memory_enabled=True):
        report["arms"].append(
            await _arm("memory", [_paraphrase(q) for q in queries], ids, mode, judge)
        )

    arms = {a["label"]: a for a in report["arms"]}
    cold = arms["cold"]

    def _delta(arm: dict[str, Any]) -> dict[str, Any]:
        return {
            "arm": arm["label"],
            "cost_usd": arm["cost_usd"],
            "cost_change_pct": (
                round(arm["cost_usd"] / cold["cost_usd"] - 1, 4) if cold["cost_usd"] else None
            ),
            "latency_change_pct": (
                round(arm["wall_seconds"] / cold["wall_seconds"] - 1, 4)
                if cold["wall_seconds"]
                else None
            ),
            "web_searches_vs_cold": round(arm["web_searches"] - cold["web_searches"], 2),
            "quality_delta": round(arm["quality"] - cold["quality"], 4) if judge else None,
        }

    report["headline"] = [_delta(a) for a in report["arms"] if a["label"] != "cold"]
    report["baseline"] = {
        "cost_usd_per_report": cold["cost_usd"],
        "wall_seconds_per_report": cold["wall_seconds"],
        "tokens_per_report": cold["input_tokens"] + cold["output_tokens"],
    }
    if output_path:
        write_json(report, output_path)
    return report


def format_table(report: dict[str, Any]) -> str:
    header = f"{'arm':<10}{'cost/report':>13}{'tokens':>10}{'tools':>7}{'cache hits':>12}{'web':>6}{'secs':>7}{'judge':>7}"
    lines = [header, "-" * len(header)]
    for arm in report["arms"]:
        cost = f"${arm['cost_usd']:.4f}" if arm["cost_usd"] else "n/a"
        lines.append(
            f"{arm['label']:<10}{cost:>13}{arm['input_tokens'] + arm['output_tokens']:>10}"
            f"{arm['tool_calls']:>7.1f}{arm['cache_hits']:>12.1f}{arm['web_searches']:>6.1f}"
            f"{arm['wall_seconds']:>7.0f}{arm['quality']:>7.2f}"
        )
    lines.append("")
    for row in report["headline"]:
        if row["cost_change_pct"] is None:
            continue
        lines.append(
            f"{row['arm']}: cost {row['cost_change_pct']:+.1%}, latency {row['latency_change_pct']:+.1%}, "
            f"web searches {row['web_searches_vs_cold']:+.1f}/report, quality {row['quality_delta']:+.2f}"
            if row["quality_delta"] is not None
            else f"{row['arm']}: cost {row['cost_change_pct']:+.1%}"
        )
    return "\n".join(lines)
