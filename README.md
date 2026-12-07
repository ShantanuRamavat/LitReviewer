# LitReviewer

A production-grade Multi-Agent Literature Review Platform built for PhD students. LitReviewer orchestrates a team of specialised AI agents to automatically conduct, fact-check, critique, and write structured academic literature review reports — complete with inline citations and research gap analysis.

**PhD mode** produces 10,000–20,000-word literature review reports with annotated research gaps, methodological critiques, and PhD-specific supplementary annotations. **General mode** produces 3,000–5,000-word research summaries.

Under the hood:

- **Hybrid retrieval with memory** — BM25 + dense vectors fused with RRF and reranked by a cross-encoder, over a knowledge base that persists across sessions. The agents search what the platform already knows before paying for a web search, and you can ask follow-up questions about any past report.
- **Native tool calling** — search tools are exposed as JSON-schema functions; the model decides when memory is enough and when the web is needed, with a deterministic fallback.
- **Verified citations** — every cited sentence is re-read against the source it cites and labelled supported / partial / unsupported, then flagged (or stripped) before you see the report.
- **Model routing per role** — each LLM job runs on the model you choose, across Groq, OpenAI, Anthropic and Gemini, backed by a benchmark that reports quality, cost and latency.
- **Versioned prompts and measured context** — prompts live in versioned files with an A/B harness; earlier findings are compressed instead of re-sent.
- **Cost and latency tracking** — tokens, dollars and seconds per agent and per report, with caching on repeated searches and embeddings.
- **MCP server** — run a review from Claude Desktop, Claude Code or Cursor.

---

## Results

Measured with the suites in [Evaluation](#evaluation). Samples are small, so read these as directional.

| What | Before | After | Setup |
|---|---|---|---|
| Retrieval, recall@1 | 0.68 (dense only) | **0.90** (hybrid + rerank) | 50 questions, 1,238-chunk corpus with off-topic distractors |
| Retrieval, MRR@10 | 0.81 | **0.93** | same |
| Unsupported cited claims | 27.0% (no fact-checker: 30 of 111 claims) | **19.2%** (with fact-checker: 19 of 99 claims) | 210 claims across 4 reports, judged by a separate model |

- **Retrieval.** recall@5 was 0.96 for every configuration, so it does not separate them: any answer the corpus contains lands in the top 5 whichever retriever is used. The gain is in ranking, as recall@1 shows. Reranking costs about 6.7 s per query on CPU.
- **Fact-checker.** It adds about $0.14 and 23 s per report. Citations are checked against the source text the system actually retrieved, which is a stricter test than "is this claim true".
- **Model routing.** On query planning, gpt-oss-20b scored the same as gpt-oss-120b (4.78 / 5) at 25% lower cost and 43% lower latency, so planning runs on the smaller model. Four models across Groq and Gemini were compared.
- **Cost.** A report written by gpt-oss-120b cost about $0.17, and 85% of that was web search rather than the LLM. Reports written by Gemini 3 Flash cost $0.18–1.54.

---

## Prerequisites

| Tool | Version | Purpose |
|---|---|---|
| Docker Desktop | ≥ 4.30 | Container runtime |
| Docker Compose | V2 (bundled with Docker Desktop) | Service orchestration |
| Python | 3.12+ | Local development only |
| [uv](https://docs.astral.sh/uv/) | latest | Python package manager |

---

## Quick Start (Docker)

### 1. Clone and configure

```bash
git clone <repo-url> nexus-research
cd nexus-research

# Copy the environment template
cp .env.example .env
```

Open `.env` and fill in the required API keys:

```dotenv
GROQ_API_KEY=your-groq-key-here
TAVILY_API_KEY=your-tavily-key-here
```

All other values have sensible defaults and do not need to be changed for local development.

### 2. Start all services

```bash
cd infrastructure
docker compose up -d
```

This starts:
- **PostgreSQL 16** on port `5432`
- **Qdrant** on port `6333`
- **Redis 7** on port `6379`
- **FastAPI backend** on port `8000`

All services include health checks — Docker Compose will wait for each dependency to be healthy before starting the backend.

### 3. Verify the health endpoint

```bash
curl http://localhost:8000/api/v1/health | python -m json.tool
```

Expected response when all services are running:

```json
{
    "status": "healthy",
    "version": "1.0.0",
    "environment": "development",
    "services": {
        "postgres": {"status": "up", "latency_ms": 3.4},
        "qdrant":   {"status": "up", "latency_ms": 8.1},
        "redis":    {"status": "up", "latency_ms": 1.2},
        "groq":     {"status": "up", "latency_ms": 0.0}
    }
}
```

HTTP 200 = all healthy. HTTP 503 = one or more services degraded (check the `services` object to identify which).

### 4. Open the API docs

Navigate to [http://localhost:8000/docs](http://localhost:8000/docs) for the interactive Swagger UI (only available in development mode).

---

## Research Modes

Pass `mode` when submitting a research request:

| Mode | Word Count | Use Case |
|---|---|---|
| `general` (default) | 3,000–5,000 words | General research summaries |
| `phd` | 10,000–20,000 words | Full academic literature reviews |

In `phd` mode the WriterAgent produces additional output: annotated research gaps, methodological critique notes, and a supplementary PhD annotations section suitable for including in a thesis introduction or literature review chapter.

---

## Development Mode (Hot Reload)

For development with automatic reload on code changes:

```bash
cd infrastructure
docker compose -f docker-compose.yml -f docker-compose.dev.yml up
```

The `backend/app/` directory is bind-mounted into the container. Any change you save is picked up within one second without rebuilding the image.

---

## Local Development (Without Docker)

To run the backend directly on your machine (still requires Docker for PostgreSQL, Qdrant, and Redis):

### 1. Start infrastructure services only

```bash
cd infrastructure
docker compose up -d postgres qdrant redis
```

### 2. Set up the Python environment

```bash
cd backend

# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment and install dependencies
uv sync

# Copy the local .env template
cp .env.example .env
# Edit .env — all URLs use "localhost" instead of Docker service names
```

### 3. Run the backend

```bash
cd backend
uv run uvicorn app.main:app --reload
```

The API is available at [http://localhost:8000](http://localhost:8000).

---

## Running Tests

The test suite is offline: no API keys, no Docker, no model downloads. Vector
search is tested against a real in-process Qdrant with stubbed models, and the
orchestration graph against stub agents.

```bash
cd backend

uv run pytest                                   # whole suite (~35s)
uv run pytest tests/unit -q                     # units only
uv run pytest --cov=app --cov-report=term-missing
```

What is covered: prompt-injection sanitising (injections removed, ordinary
academic sentences kept), citation-claim extraction and rate maths, BM25
encoding, hybrid/dense/sparse retrieval and reranking, memory coverage,
the tool-calling loop and its fallbacks, cost attribution across concurrent
runs, per-role model routing, prompt versioning, context compression, caching,
and the workflow loop including the citation guardrail.

---

## Evaluation

Six suites, each writing a JSON report and printing a summary table. Unlike the
tests, these call real models and cost money.

```bash
cd backend

# Retrieval: recall@1/5/10 and MRR for BM25 vs dense vs hybrid, before/after reranking.
# Builds a corpus by searching the web once for each of the 50 benchmark questions.
uv run python -m eval.cli retrieval --rebuild
uv run python -m eval.cli retrieval --corpus-file mycorpus.jsonl   # offline, no Tavily

# Models: quality, cost and latency per model, with a routing recommendation.
uv run python -m eval.cli models --models groq:llama-3.1-8b-instant,openai:gpt-4o-mini
uv run python -m eval.cli models --models openai:gpt-4o-mini,anthropic:claude-sonnet-4-6 \
  --benchmarks report --queries 2           # full pipeline per model (slow, pricier)

# Guardrails: unsupported-claim rate with vs without the fact-checker,
# plus a planted prompt-injection source the report must not echo.
uv run python -m eval.cli guardrails --queries 2

# Prompts: A/B two prompt versions end-to-end.
uv run python -m eval.cli prompts --variants research/synthesizer=v1 research/synthesizer=v2

# Context: tokens saved vs quality kept, per compression mode.
uv run python -m eval.cli context --queries 2

# Cost: dollars and seconds per report — cold vs cached vs memory.
uv run python -m eval.cli cost --queries 2

# Iterations: the original single-pass vs multi-iteration comparison.
uv run python -m eval.cli iterations --dry-run
```

**Reading the numbers.** Each report carries what you need to interpret it:
model routing, a prompt fingerprint, corpus provenance, and a `caveats` list
where the method has limits. Retrieval relevance uses the answer-in-passage
proxy (a passage counts as relevant if it contains the known answer) — the
same approximation used in open-domain QA work, biased in both directions but
identically for every configuration being compared. Claim verdicts come from
an LLM or NLI judge that is itself imperfect, and citations whose source text
was not retained are excluded as `unverifiable` rather than scored. With a
handful of queries per arm, treat results as directional.

---

## Prompt Versioning

Prompts are files, not string literals:

```
backend/app/prompts/
├── registry.json                     # active version of every prompt
├── research/planner/v1.md
├── research/planner/v2.md            # current
├── research/synthesizer/v1.md
└── writer/body_section/v1.md ...
```

To change a prompt: add `vN+1.md`, bump `registry.json`, then run the A/B suite
against the previous version. Never edit a version that has already been
evaluated — old versions are what make comparisons possible. `PROMPT_VERSIONS`
pins versions at runtime without touching the registry.

---

## Follow-Up Questions (memory)

Every source fetched and every report written is stored in the knowledge base,
so earlier research answers later questions:

```bash
# About one report — answered from its sections and the sources it cited
curl -s -X POST http://localhost:8000/api/v1/reports/$REPORT_ID/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "Which paper reported the lowest logical error rate?"}' | python -m json.tool

# Across everything researched so far
curl -s -X POST http://localhost:8000/api/v1/memory/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "What have past reviews said about qLDPC codes?"}' | python -m json.tool

# Raw hybrid retrieval, for debugging relevance
curl -s "http://localhost:8000/api/v1/memory/search?q=surface+code&k=5&mode=hybrid" | python -m json.tool

# Cost, latency, model routing and prompt versions for a run
curl -s http://localhost:8000/api/v1/research/$SESSION_ID/usage | python -m json.tool
```

Answers are generated only from retrieved passages and carry `[n]` citations to
them; the UI exposes the same thing under each report.

---

## MCP Server

Expose the platform to Claude Desktop, Claude Code or Cursor. The MCP server is
a thin client over the REST API, so runs started from an MCP client are
persisted, cost-tracked and visible in the web UI like any other.

```bash
cd backend
uv run python -m app.mcp_server                      # stdio
uv run python -m app.mcp_server --http --port 8765   # streamable HTTP
```

Claude Desktop (`claude_desktop_config.json`) or Cursor (`.cursor/mcp.json`):

```json
{
  "mcpServers": {
    "litreviewer": {
      "command": "uv",
      "args": ["--directory", "/absolute/path/to/litreviewer/backend", "run", "python", "-m", "app.mcp_server"],
      "env": { "LITREVIEWER_API_URL": "http://localhost:8000/api/v1" }
    }
  }
}
```

For Claude Code: `claude mcp add litreviewer -- uv --directory /abs/path/backend run python -m app.mcp_server`

Tools: `research`, `start_research`, `get_research_status`, `get_report`,
`ask_report`, `ask_knowledge_base`, `search_knowledge_base`, `get_run_usage`.
The backend must be running — the server talks to it over HTTP.

---

## Project Structure

```
nexus-research/
├── backend/
│   ├── app/
│   │   ├── main.py              # App factory + lifespan
│   │   ├── config.py            # Settings (pydantic-settings)
│   │   ├── core/                # Logging, exceptions, middleware
│   │   ├── db/                  # Postgres, Qdrant, Redis clients
│   │   ├── llm/                 # Provider-agnostic LLM client + per-role model registry
│   │   │   ├── registry.py      #   role → provider:model routing, usage callbacks
│   │   │   └── pricing.json     #   $/1M tokens per model (cost tracking)
│   │   ├── prompts/             # Versioned prompt files + registry.json
│   │   ├── rag/                 # Ingestion, chunking, embedding, hybrid retrieval
│   │   │   ├── sparse.py        #   BM25 term weights for Qdrant sparse vectors
│   │   │   ├── reranker.py      #   cross-encoder reranking
│   │   │   ├── retriever.py     #   dense / sparse / hybrid (RRF) + rerank
│   │   │   └── memory.py        #   persistent knowledge base, recall, follow-up Q&A
│   │   ├── guardrails/          # Prompt-injection sanitiser, citation checker
│   │   ├── context/             # Context compression + token counting
│   │   ├── observability/       # Per-agent cost and latency tracking
│   │   ├── cache/               # Search + embedding cache (Redis or in-process)
│   │   ├── tools/               # Function-calling tools (JSON schema)
│   │   └── mcp_server.py        # MCP server (stdio / streamable HTTP)
│   │   ├── agents/
│   │   │   ├── research/        # ResearchAgent — RAG + Tavily web search
│   │   │   ├── factchecker/     # FactCheckerAgent — claim verification
│   │   │   ├── critic/          # CriticAgent — quality scoring + gap detection
│   │   │   └── writer/          # WriterAgent — sectional report generation
│   │   ├── graph/               # ResearchWorkflow — top-level LangGraph orchestration
│   │   └── features/
│   │       ├── health/          # GET /api/v1/health
│   │       └── research/        # POST /api/v1/research
│   ├── eval/                    # Evaluation suites (retrieval, models, guardrails, …)
│   │   └── datasets/            #   50-question retrieval test set
│   ├── tests/                   # Offline unit + integration tests
│   ├── Dockerfile
│   └── pyproject.toml
├── infrastructure/
│   ├── docker-compose.yml
│   ├── docker-compose.dev.yml
│   └── postgres/init.sql
├── docs/
│   └── system-design.md
└── .env.example
```

---

## Environment Variables Reference

### Required

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | Groq API key — free tier at [console.groq.com](https://console.groq.com) |
| `TAVILY_API_KEY` | Tavily Search API key — get one at [tavily.com](https://tavily.com) |

### LLM Providers and per-role routing

Four providers are supported: `groq` (default), `openai`, `anthropic`, `gemini`.
Set `LLM_PROVIDER` for the global default plus that provider's API key.

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `groq` | Global provider: `groq` / `openai` / `anthropic` / `gemini` |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq model identifier |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | — / `gpt-4o-mini` | OpenAI credentials and model |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL` | — / `claude-sonnet-4-6` | Anthropic credentials and model |
| `GEMINI_API_KEY` / `GEMINI_MODEL` | — / `gemini-2.5-flash` | Gemini credentials and model |

Every LLM job is a **role**, and each role can run on a different model
(`MODEL_<ROLE>=provider:model`). That is how a cheap model ends up writing
search queries while a strong one writes the report:

```dotenv
MODEL_PLANNER=groq:llama-3.1-8b-instant      # short, structured, high volume
MODEL_SYNTHESIZER=groq:llama-3.3-70b-versatile
MODEL_WRITER=anthropic:claude-sonnet-4-6     # long-form quality matters most
MODEL_CITATION_JUDGE=openai:gpt-4o-mini      # cheap, strict, batched
```

| Role | Job |
|---|---|
| `planner` | Turns the question into targeted search queries |
| `tool_agent` | Decides which search tools to call |
| `synthesizer` | Extracts structured findings from sources |
| `factchecker` | Verifies findings against counter-evidence |
| `critic` | Scores research quality and drives the loop |
| `writer` | Writes the report, section by section |
| `citation_judge` | Checks each claim against its cited source |
| `compressor` | Summarises earlier findings for the next iteration |
| `qa` | Answers follow-up questions from memory |
| `eval_judge` | Independent judge used by the eval suites |

Decide the routing with data rather than vibes:

```bash
cd backend
uv run python -m eval.cli models   --models groq:llama-3.1-8b-instant,groq:llama-3.3-70b-versatile,openai:gpt-4o-mini   --benchmarks plan --queries 3
```

The suite prints quality, cost per run and latency per model, then recommends
the cheapest model within a quality tolerance of the best. Legacy
`RESEARCH_LLM_PROVIDER` / `WRITER_LLM_PROVIDER` / `CRITIC_LLM_PROVIDER` /
`FACTCHECKER_LLM_PROVIDER` overrides still work and apply to that agent's roles.

### Infrastructure

| Variable | Default | Description |
|---|---|---|
| `ENVIRONMENT` | `development` | `development` / `staging` / `production` |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |
| `POSTGRES_URL` | `postgresql+asyncpg://...@postgres:5432/research` | Async PostgreSQL URL |
| `QDRANT_URL` | `http://qdrant:6333` | Qdrant REST API URL |
| `REDIS_URL` | `redis://redis:6379` | Redis connection URL |

### Research Tuning

| Variable | Default | Description |
|---|---|---|
| `MAX_ITERATIONS` | `3` | Max research loop iterations before writing |
| `MIN_QUALITY_SCORE` | `0.7` | Min CriticAgent score required to proceed to writing |
| `RAG_TOP_K` | `8` | Number of chunks retrieved from Qdrant per query |
| `TAVILY_MAX_RESULTS` | `8` | Max web search results per Tavily query |
| `RATE_LIMIT_PER_MINUTE` | `10` | Max research requests per IP per minute |
| `ENABLE_FACTCHECKER` | `true` | Run the FactChecker agent |
| `DROP_DISPUTED_FINDINGS` | `true` | Exclude findings the FactChecker disputed before writing |
| `RESEARCH_TOOL_CALLING` | `true` | Model decides which search tools to call (native function calling) |
| `RESEARCH_MAX_TOOL_ROUNDS` | `4` | Upper bound on tool-calling rounds per research pass |

### Retrieval, memory and guardrails

| Variable | Default | Description |
|---|---|---|
| `RETRIEVAL_MODE` | `hybrid` | `dense` (vectors), `sparse` (BM25) or `hybrid` (RRF fusion) |
| `RETRIEVAL_PREFETCH_K` | `30` | Candidates per retriever before fusion and reranking |
| `RERANK_ENABLED` | `true` | Rerank fused candidates with a cross-encoder |
| `RERANKER_MODEL` | `BAAI/bge-reranker-base` | Cross-encoder model (first run downloads ≈1.1 GB) |
| `QDRANT_COLLECTION_NAME` | `litreviewer_kb` | Collection using named `dense` + `bm25` vectors |
| `MEMORY_ENABLED` | `true` | Store fetched sources and reports; search them before the web |
| `MEMORY_MIN_RERANK_SCORE` | `0.5` | Score above which a memory passage counts as a strong match |
| `MEMORY_MIN_HITS` | `3` | Strong matches needed before a query is treated as already covered |
| `SANITIZE_WEB_CONTENT` | `true` | Strip instruction-like text from fetched pages (prompt-injection defence) |
| `CITATION_CHECK_ENABLED` | `true` | Verify every cited claim against its source |
| `CITATION_CHECK_METHOD` | `llm` | `llm` (judge model) or `nli` (local entailment model) |
| `CITATION_GUARDRAIL_ACTION` | `flag` | `flag` reports unsupported claims; `remove` deletes them |
| `CONTEXT_COMPRESSION` | `extractive` | Carry earlier findings forward as `off` / `extractive` / `llm` |
| `PROMPT_VERSIONS` | `{}` | Pin prompt versions, e.g. `{"research/synthesizer": "v1"}` |
| `CACHE_ENABLED` | `true` | Cache repeated web searches and embeddings |
| `CACHE_SEARCH_TTL_SECONDS` | `604800` | Search cache TTL (7 days) |
| `CACHE_EMBEDDING_TTL_SECONDS` | `2592000` | Embedding cache TTL (30 days) |

---

## Useful Commands

```bash
# Stop all services
docker compose -C infrastructure down

# Stop and remove all data volumes (full reset)
docker compose -C infrastructure down -v

# Tail backend logs
docker compose -C infrastructure logs -f backend

# Check health from the terminal
curl -s http://localhost:8000/api/v1/health | python -m json.tool

# Open a psql shell
docker exec -it infrastructure-postgres-1 psql -U research_user -d research

# Open a redis-cli shell
docker exec -it infrastructure-redis-1 redis-cli

# Open the Qdrant web UI
open http://localhost:6333/dashboard
```

---

## Milestone Progress

| Milestone | Status | Description |
|---|---|---|
| M1 — Infrastructure | ✅ Complete | FastAPI, health endpoint, Docker Compose, all DB clients |
| M2 — Database Models | ✅ Complete | SQLAlchemy models, Alembic migrations, session CRUD |
| M3 — Research Agent | ✅ Complete | LangGraph graph, native tool calling, Tavily + hybrid RAG |
| M4 — Writer Agent | ✅ Complete | WriterAgent, PhD mode, sectional report output |
| M5 — RAG Pipeline | ✅ Complete | Hybrid BM25 + dense retrieval, RRF fusion, cross-encoder reranking |
| M6 — Memory | ✅ Complete | Persistent knowledge base, memory-before-web, follow-up Q&A |
| M7 — Guardrails | ✅ Complete | Prompt-injection sanitising, citation verification |
| M8 — Observability | ✅ Complete | Per-agent cost/latency tracking, search + embedding caching |
| M9 — Evaluation | ✅ Complete | Six suites: retrieval, models, guardrails, prompts, context, cost |
| M10 — MCP Server | ✅ Complete | 8 tools over stdio / streamable HTTP |
| M11 — Report API | ✅ Complete | Report retrieval, history, usage and ask endpoints |
| M12 — Frontend | ✅ Complete | Next.js UI, verification strip, follow-up questions |
| M13 — Streaming | 🔜 Next | SSE endpoint for real-time agent progress |
