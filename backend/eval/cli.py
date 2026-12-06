"""
LitReviewer evaluation CLI.

    uv run python -m eval.cli <suite> [options]

Suites
------
retrieval   BM25 vs dense vs hybrid, before and after reranking (recall@5, MRR)
                uv run python -m eval.cli retrieval --rebuild
                uv run python -m eval.cli retrieval --corpus-file corpus.jsonl   # offline
models      quality / cost / latency per model, per role, with a routing recommendation
                uv run python -m eval.cli models --models groq:llama-3.1-8b-instant,openai:gpt-4o-mini \
                    --benchmarks plan --queries 3
guardrails  unsupported-claim rate with vs without the fact-checker, plus a
            planted prompt-injection test
                uv run python -m eval.cli guardrails --queries 2
prompts     A/B two prompt versions through the full pipeline
                uv run python -m eval.cli prompts --variants research/synthesizer=v1 research/synthesizer=v2
context     context compression: tokens saved vs quality kept
                uv run python -m eval.cli context --queries 2
cost        cost and latency per report: cold vs cached vs memory
                uv run python -m eval.cli cost --queries 2
iterations  the original single-pass vs multi-iteration report comparison
                uv run python -m eval.cli iterations --dry-run

Every suite writes a JSON report (``--output``) and prints a summary table.
``retrieval`` needs no LLM keys when given ``--corpus-file``; the others call
the configured models and cost real money.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import sys
from pathlib import Path

DEFAULT_OUTPUTS = {
    "retrieval": "eval_retrieval.json",
    "models": "eval_models.json",
    "guardrails": "eval_guardrails.json",
    "prompts": "eval_prompts.json",
    "context": "eval_context.json",
    "cost": "eval_cost.json",
    "iterations": "eval_results.json",
}


def _make_stdout_printable() -> None:
    """Windows consoles default to cp1252, where printing the result tables
    (which contain arrows and other non-cp1252 characters) raises
    UnicodeEncodeError *after* the measurements are already done. Force UTF-8
    and degrade anything unmappable rather than losing the run's output."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            with contextlib.suppress(OSError, ValueError):
                reconfigure(encoding="utf-8", errors="replace")


def safe_print(text: str) -> None:
    """Print ``text``, replacing characters the console cannot encode."""
    try:
        print(text)
    except UnicodeEncodeError:  # pragma: no cover - only on a legacy code page
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        print(text.encode(encoding, "replace").decode(encoding, "replace"))


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )


def _parse_variants(items: list[str]) -> list[dict[str, str]]:
    """``research/synthesizer=v1`` → ``[{"research/synthesizer": "v1"}]``.

    Several pins in one variant are separated by commas:
    ``research/planner=v2,research/synthesizer=v2``.
    """
    variants: list[dict[str, str]] = []
    for item in items:
        variant: dict[str, str] = {}
        for pair in item.split(","):
            if not pair.strip():
                continue
            name, _, version = pair.partition("=")
            if not version:
                raise SystemExit(f"Bad --variants entry {pair!r}; expected name=version.")
            variant[name.strip()] = version.strip()
        variants.append(variant)
    return variants


async def _run(args: argparse.Namespace) -> int:
    from eval.common import services, write_json  # noqa: PLC0415

    output = args.output or DEFAULT_OUTPUTS[args.suite]

    if args.suite == "retrieval":
        from eval import retrieval  # noqa: PLC0415

        corpus_file = Path(args.corpus_file) if args.corpus_file else None
        async with services(need_llm=False, collections=[retrieval.EVAL_COLLECTION]):
            report = await retrieval.run_retrieval_eval(
                limit=args.queries,
                corpus_file=corpus_file,
                rebuild=args.rebuild,
                corpus_mode=args.corpus_mode,
            )
        write_json(report, output)
        safe_print("\n" + retrieval.format_table(report))

    elif args.suite == "models":
        from eval import models as models_eval  # noqa: PLC0415

        specs = [m.strip() for m in args.models.split(",") if m.strip()]
        if not specs:
            raise SystemExit(
                "--models is required, e.g. --models groq:llama-3.1-8b-instant,openai:gpt-4o-mini"
            )
        benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
        async with services():
            report = await models_eval.run_model_eval(
                specs,
                benchmarks=benchmarks,
                limit=args.queries,
                mode=args.mode,
                tolerance=args.tolerance,
                output_path=output,
            )
        safe_print("\n" + models_eval.format_table(report))

    elif args.suite == "guardrails":
        from eval import guardrails  # noqa: PLC0415

        async with services():
            report = await guardrails.run_guardrail_eval(
                limit=args.queries,
                mode=args.mode,
                method=args.method,
                injection=not args.no_injection,
                output_path=output,
            )
        safe_print("\n" + guardrails.format_table(report))

    elif args.suite in ("prompts", "context"):
        from eval import prompts_eval  # noqa: PLC0415

        async with services():
            if args.suite == "prompts":
                variants = _parse_variants(args.variants) if args.variants else [{}]
                report = await prompts_eval.run_prompt_eval(
                    variants, limit=args.queries, mode=args.mode, output_path=output
                )
            else:
                methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())
                report = await prompts_eval.run_context_eval(
                    methods=methods, limit=args.queries, mode=args.mode, output_path=output
                )
        safe_print("\n" + prompts_eval.format_table(report))

    elif args.suite == "cost":
        from eval import cost as cost_eval  # noqa: PLC0415

        async with services():
            report = await cost_eval.run_cost_eval(
                limit=args.queries, mode=args.mode, judge=not args.no_judge, output_path=output
            )
        safe_print("\n" + cost_eval.format_table(report))

    elif args.suite == "iterations":
        from eval.iterations import run_cli  # noqa: PLC0415

        args.output = output
        return await run_cli(args)

    safe_print(f"\nFull results written to: {output}")
    return 0


def _add_common(parser: argparse.ArgumentParser, *, default_queries: int | None) -> None:
    parser.add_argument(
        "--queries",
        type=int,
        default=default_queries,
        metavar="N",
        help="Use only the first N benchmark queries.",
    )
    parser.add_argument(
        "--mode",
        default="general",
        choices=["general", "phd"],
        help="Report mode for pipeline runs (default: general).",
    )
    parser.add_argument(
        "--output", default=None, metavar="PATH", help="Where to write the JSON report."
    )
    parser.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="eval.cli",
        description="LitReviewer evaluation suites.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subparsers = parser.add_subparsers(dest="suite", required=True)

    retrieval = subparsers.add_parser(
        "retrieval", help="Retrieval quality: recall@k, MRR, rerank gain."
    )
    _add_common(retrieval, default_queries=None)
    retrieval.add_argument(
        "--rebuild", action="store_true", help="Rebuild the eval corpus from scratch."
    )
    retrieval.add_argument(
        "--corpus-file",
        default=None,
        metavar="PATH",
        help="JSONL corpus to ingest instead of searching the web (offline).",
    )
    retrieval.add_argument(
        "--corpus-mode",
        default="topics",
        choices=["topics", "questions"],
        help=(
            "'topics' (default) searches each question's topic and adds distractors, so recall "
            "can discriminate between retrievers; 'questions' searches the questions themselves, "
            "which saturates recall@5 near 1.0 and is only a smoke test."
        ),
    )

    models = subparsers.add_parser("models", help="Compare models by quality, cost and latency.")
    _add_common(models, default_queries=3)
    models.add_argument(
        "--models", required=True, metavar="SPECS", help="Comma-separated provider:model specs."
    )
    models.add_argument(
        "--benchmarks",
        default="plan",
        metavar="LIST",
        help="'plan' (cheap) and/or 'report' (full pipeline). Default: plan.",
    )
    models.add_argument(
        "--tolerance",
        type=float,
        default=0.15,
        help="Quality points to trade for a cheaper model (default: 0.15).",
    )

    guardrails = subparsers.add_parser(
        "guardrails", help="Unsupported-claim rate and injection resistance."
    )
    _add_common(guardrails, default_queries=3)
    guardrails.add_argument(
        "--method", default=None, choices=["llm", "nli"], help="Citation checker."
    )
    guardrails.add_argument(
        "--no-injection", action="store_true", help="Skip the prompt-injection suite."
    )

    prompts = subparsers.add_parser("prompts", help="A/B prompt versions.")
    _add_common(prompts, default_queries=3)
    prompts.add_argument(
        "--variants",
        nargs="+",
        default=None,
        metavar="NAME=VERSION",
        help="One entry per arm; comma-separate several pins within an arm.",
    )

    context = subparsers.add_parser("context", help="Context compression: tokens saved vs quality.")
    _add_common(context, default_queries=2)
    context.add_argument("--methods", default="off,extractive,llm", metavar="LIST")

    cost = subparsers.add_parser(
        "cost", help="Cost and latency per report: cold vs cached vs memory."
    )
    _add_common(cost, default_queries=2)
    cost.add_argument(
        "--no-judge", action="store_true", help="Skip judging (cheaper, cost numbers only)."
    )

    iterations = subparsers.add_parser("iterations", help="Single-pass vs multi-iteration reports.")
    _add_common(iterations, default_queries=None)
    iterations.add_argument("--dry-run", action="store_true", help="Only 2 queries — smoke test.")

    args = parser.parse_args()
    _make_stdout_printable()
    _setup_logging(args.log_level)
    if not hasattr(args, "dry_run"):
        args.dry_run = False
    try:
        sys.exit(asyncio.run(_run(args)))
    except KeyboardInterrupt:
        print("\nInterrupted — partial results may have been written.")
        sys.exit(130)


if __name__ == "__main__":
    main()
