# System Design Document
## Multi-Agent Research Platform — Complete Architecture

| Field | Value |
|---|---|
| Product | LitReviewer |
| Version | 1.0 — MVP |
| Author | Staff AI Engineer / Technical Architect |
| Date | 2026-06-08 |
| Status | Approved for Engineering |

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Frontend Architecture](#2-frontend-architecture)
3. [Backend Architecture](#3-backend-architecture)
4. [Agent Architecture](#4-agent-architecture)
5. [RAG Pipeline](#5-rag-pipeline)
6. [Vector Database Design](#6-vector-database-design)
7. [Authentication Design](#7-authentication-design)
8. [Report Generation Pipeline](#8-report-generation-pipeline)
9. [Data Flow: End-to-End Request Lifecycle](#9-data-flow-end-to-end-request-lifecycle)
10. [Infrastructure & Deployment](#10-infrastructure--deployment)
11. [Error Handling Strategy](#11-error-handling-strategy)
12. [Guardrails & Verification](#12-guardrails--verification)
13. [Cost, Latency & Context Engineering](#13-cost-latency--context-engineering)
14. [Evaluation](#14-evaluation)
15. [MCP Server](#15-mcp-server)

---

## 1. System Overview

### 1.1 Top-Level Architecture

```mermaid
graph TB
    subgraph CLIENT["Client Layer"]
        B[Browser]
    end

    subgraph FRONTEND["Frontend — Next.js 15"]
        UI_RESEARCH[Research Page]
        UI_REPORT[Report Viewer]
        UI_HISTORY[History Page]
        SSE_HOOK[useStream Hook]
        API_CLIENT[API Client]
    end

    subgraph BACKEND["Backend — FastAPI"]
        ROUTER[API Router v1]
        RESEARCH_SVC[Research Service]
        STREAM_SVC[Streaming Service]
        PDF_SVC[PDF Service]
        RAG_SVC[RAG Service]
    end

    subgraph GRAPH["Orchestration — LangGraph"]
        ORCHESTRATOR[Graph Orchestrator]
        R_AGENT[Research Agent]
        FC_AGENT[Fact-Checker Agent]
        CR_AGENT[Critic Agent]
        W_AGENT[Writer Agent]
        CI_AGENT[Citation Agent]
    end

    subgraph DATA["Data Layer"]
        PG[(PostgreSQL)]
        QD[(Qdrant)]
        RD[(Redis)]
    end

    subgraph EXTERNAL["External Services"]
        GROQ[Groq llama-3.3-70b]
        TAVILY[Tavily Search API]
    end

    B --> FRONTEND
    FRONTEND -->|REST + polling| ROUTER
    ROUTER --> RESEARCH_SVC
    ROUTER --> PDF_SVC
    RESEARCH_SVC --> ORCHESTRATOR
    ORCHESTRATOR --> R_AGENT
    ORCHESTRATOR --> FC_AGENT
    ORCHESTRATOR --> CR_AGENT
    ORCHESTRATOR --> W_AGENT
    R_AGENT --> TAVILY
    FC_AGENT --> TAVILY
    R_AGENT & FC_AGENT --> QD
    R_AGENT & FC_AGENT & CR_AGENT & W_AGENT --> GROQ
    RESEARCH_SVC --> PG
    RESEARCH_SVC --> RD
    RAG_SVC --> QD
```

### 1.2 Key Design Principles

| Principle | Application |
|---|---|
| **Separation of concerns** | Each agent, service, and layer has a single, clearly bounded responsibility |
| **Explicit state** | LangGraph's typed state object is the single source of truth during a session |
| **Fail gracefully** | Every agent failure produces a partial result rather than a hard crash |
| **Observable by default** | Every agent execution is logged with input, output, and duration |
| **Config over code** | All tunable parameters (iteration limits, thresholds, model names) live in env vars |

---

## 2. Frontend Architecture

### 2.1 Application Structure

```mermaid
graph TD
    subgraph APP["Next.js 15 App Router"]
        ROOT_LAYOUT[RootLayout\nGlobal providers, fonts, theme]

        subgraph PAGES["Pages"]
            HOME["/ — Home\nResearch input + live progress"]
            REPORT["/reports/[id]\nReport viewer + export"]
            HISTORY["/history\nPast sessions list"]
        end

        subgraph PROVIDERS["Context Providers"]
            QUERY_PROVIDER[TanStack Query Provider]
            THEME_PROVIDER[Theme Provider]
        end
    end

    subgraph COMPONENTS["Components"]
        subgraph RESEARCH_COMP["research/"]
            RI[ResearchInput\nQuery form + submit]
            AP[AgentProgress\nLive step tracker]
            SS[StreamingStatus\nActive agent indicator]
        end

        subgraph REPORT_COMP["report/"]
            RV[ReportViewer\nSection renderer]
            CL[CitationList\nBibliography]
            EB[ExportButton\nPDF download trigger]
            SC[SourceCard\nSource preview]
        end

        subgraph HISTORY_COMP["history/"]
            HL[HistoryList\nSession list]
            HI[HistoryItem\nSingle row]
            HF[HistoryFilter\nStatus filter]
        end

        subgraph UI["ui/ — Shadcn primitives"]
            BUTTON[Button]
            BADGE[Badge]
            CARD[Card]
            SCROLL[ScrollArea]
            SHEET[Sheet]
            PROGRESS[Progress]
        end
    end

    subgraph HOOKS["Hooks"]
        USE_RESEARCH[useResearch\nStart + poll session]
        USE_STREAM[useStream\nSSE event consumer]
        USE_HISTORY[useHistory\nFetch + paginate history]
        USE_REPORT[useReport\nFetch report by ID]
    end

    subgraph LIB["lib/"]
        API_TS[api.ts\nTyped fetch wrappers]
        SSE_TS[sse.ts\nEventSource manager]
        UTILS[utils.ts\nFormatters, helpers]
    end

    ROOT_LAYOUT --> PROVIDERS
    PROVIDERS --> PAGES
    HOME --> RESEARCH_COMP
    REPORT --> REPORT_COMP
    HISTORY --> HISTORY_COMP
    RESEARCH_COMP & REPORT_COMP & HISTORY_COMP --> UI
    HOME --> USE_RESEARCH
    HOME --> USE_STREAM
    HISTORY --> USE_HISTORY
    REPORT --> USE_REPORT
    USE_RESEARCH & USE_HISTORY & USE_REPORT --> API_TS
    USE_STREAM --> SSE_TS
```

### 2.2 State Management Strategy

The frontend uses a **three-tier state model**:

| State Type | Tool | What Lives Here |
|---|---|---|
| **Server state** | TanStack Query | Report content, history list, session status — all fetched from the API and cached |
| **Stream state** | Custom `useStream` hook | Real-time agent events from SSE — ephemeral, never persisted |
| **UI state** | React `useState` / `useReducer` | Form values, modal open/close, active tab — local component concerns |

No global state manager (Redux, Zustand) is required in MVP. TanStack Query handles cache invalidation when a session completes.

### 2.3 SSE Client Flow

```mermaid
sequenceDiagram
    participant U as User
    participant UI as ResearchInput
    participant Hook as useStream
    participant SSE as EventSource
    participant BE as FastAPI SSE Endpoint

    U->>UI: Submits research query
    UI->>BE: POST /api/v1/research/start
    BE-->>UI: { session_id, status: "running" }
    UI->>Hook: open(session_id)
    Hook->>SSE: new EventSource(/research/stream/:id)
    SSE->>BE: GET /research/stream/:id
    BE-->>SSE: event: agent_start (ResearchAgent)
    SSE-->>Hook: onmessage
    Hook-->>UI: agentEvents state update
    BE-->>SSE: event: agent_end (ResearchAgent)
    BE-->>SSE: event: agent_start (FactCheckerAgent)
    SSE-->>Hook: onmessage × N
    BE-->>SSE: event: graph_complete { report_id }
    SSE-->>Hook: onmessage
    Hook->>SSE: close()
    Hook-->>UI: reportId → navigate to /reports/:id
```

### 2.4 Page Breakdown

**Home Page (`/`)**
- Left panel: `ResearchInput` with query textarea, optional settings drawer (max iterations, quality threshold)
- Right/below: `AgentProgress` — vertical timeline of agent steps; each step shows icon, name, plain-English description, elapsed time, and status (pending / active / complete / failed)
- Bottom: `StreamingStatus` — shows current active agent with animated indicator

**Report Page (`/reports/[id]`)**
- Header: report title, quality score badge, research date, word count
- Body: `ReportViewer` — renders sections with headings, body text with `[1]`-style superscript citation markers
- Right sidebar: `SourceCard` list — each source shows favicon, domain, title, and link
- Bottom: `CitationList` — numbered bibliography
- Sticky footer: `ExportButton` — "Download PDF"

**History Page (`/history`)**
- Filter bar: status pills (All / Complete / Running / Failed), sort (Newest / Oldest)
- `HistoryList`: paginated list of `HistoryItem` rows showing query preview, date, status badge, report link, delete action

### 2.5 Routing & Navigation

```mermaid
graph LR
    HOME["/\nHome"] -->|session complete| REPORT["/reports/[id]\nReport"]
    HOME -->|nav link| HISTORY["/history\nHistory"]
    HISTORY -->|click report| REPORT
    REPORT -->|back| HISTORY
    REPORT -->|new research| HOME
```

---

## 3. Backend Architecture

### 3.1 Layer Diagram

```mermaid
graph TD
    subgraph API["API Layer — FastAPI"]
        MW_LOG[Logging Middleware]
        MW_CORS[CORS Middleware]
        MW_RATE[Rate Limit Middleware]
        ROUTER_V1[APIRouter /api/v1]
        EP_RESEARCH[research.py\n/research/start\n/research/stream/:id\n/research/:id]
        EP_REPORTS[reports.py\n/reports/:id\n/reports/:id/export/pdf]
        EP_HISTORY[history.py\n/history\n/history/:id]
        EP_HEALTH[health.py\n/health]
    end

    subgraph SERVICE["Service Layer"]
        SVC_RESEARCH[ResearchService\nOrchestrates graph execution]
        SVC_STREAM[StreamingService\nSSE event queue + emitter]
        SVC_PDF[PDFService\nHTML template → PDF bytes]
        SVC_RAG[RAGService\nIngestion + retrieval]
    end

    subgraph GRAPH["Graph Layer — LangGraph"]
        GRAPH_BUILDER[GraphBuilder\nCompiles the StateGraph]
        GRAPH_STATE[GraphState\nTypedDict — shared state]
        GRAPH_NODES[Node wrappers\nper agent]
        GRAPH_EDGES[Conditional edges\nquality gate logic]
    end

    subgraph DB["Database Layer"]
        DB_PG[PostgreSQL\nSQLAlchemy async]
        DB_QD[Qdrant\nqdrant-client]
        DB_RD[Redis\naioredis]
    end

    ROUTER_V1 --> EP_RESEARCH & EP_REPORTS & EP_HISTORY & EP_HEALTH
    MW_LOG & MW_CORS & MW_RATE --> ROUTER_V1
    EP_RESEARCH --> SVC_RESEARCH & SVC_STREAM
    EP_REPORTS --> SVC_PDF
    SVC_RESEARCH --> GRAPH_BUILDER
    GRAPH_BUILDER --> GRAPH_STATE
    GRAPH_STATE --> GRAPH_NODES
    GRAPH_NODES --> GRAPH_EDGES
    SVC_RESEARCH & SVC_STREAM --> DB_RD
    SVC_RESEARCH --> DB_PG
    SVC_RAG --> DB_QD
```

### 3.2 Request Lifecycle (Research Start)

```mermaid
sequenceDiagram
    participant C as Client
    participant EP as research.py
    participant SVC as ResearchService
    participant RD as Redis
    participant PG as PostgreSQL
    participant GRAPH as LangGraph

    C->>EP: POST /research/start { query }
    EP->>EP: Validate request (Pydantic)
    EP->>PG: INSERT research_sessions (status=running)
    PG-->>EP: session_id
    EP->>RD: SET stream:{session_id} = []
    EP->>SVC: run_async(session_id, query)
    Note over SVC: Spawns background task
    EP-->>C: 202 { session_id, status: "running" }
    SVC->>GRAPH: graph.ainvoke(initial_state)
    GRAPH-->>SVC: streams events via callback
    SVC->>RD: RPUSH stream:{session_id} event
    GRAPH-->>SVC: final GraphState
    SVC->>PG: INSERT reports, findings, citations
    SVC->>PG: UPDATE research_sessions status=complete
    SVC->>RD: RPUSH stream:{session_id} graph_complete
```

### 3.3 Service Responsibilities

#### ResearchService
- Creates the session record in PostgreSQL
- Compiles and invokes the LangGraph `StateGraph`
- Subscribes to node-level callbacks to push SSE events to Redis
- Persists the final `GraphState` (report, findings, citations) to PostgreSQL
- Updates session status to `complete` or `failed`

#### StreamingService
- Holds a Redis pub/sub channel keyed to `session_id`
- The SSE endpoint consumes events from this channel via `async for`
- Formats each raw event into a properly structured SSE envelope
- Closes the stream on `graph_complete` or `error` event

#### RAGService
- Accepts a list of `(text, source_url)` tuples from the ResearchAgent
- Calls the `Embedder` to produce vectors
- Upserts points into Qdrant under the current `session_id`
- Exposes a `retrieve(query, session_id, k)` method for agent use

#### PDFService
- Accepts a `report_id`
- Fetches the report from PostgreSQL
- Renders an HTML template (Jinja2) with sections, citations, and bibliography
- Converts HTML to PDF bytes using WeasyPrint
- Returns bytes to the API endpoint for streaming download

### 3.4 Middleware Stack

```mermaid
graph LR
    REQ[Incoming Request] --> CORS[CORS Middleware\nAllow frontend origin]
    CORS --> RATE[Rate Limit\n10 req/min/IP on /research/start]
    RATE --> LOG[Structured Logging\nrequest_id, path, method, duration]
    LOG --> ROUTER[API Router]
    ROUTER --> HANDLER[Route Handler]
    HANDLER --> ERR[Exception Handler\nFormats 4xx / 5xx as JSON]
    ERR --> RES[Response]
```

### 3.5 Configuration Management

All settings are loaded once at startup from environment variables via `pydantic-settings`. No settings are read at request time. Categories:

| Category | Variables |
|---|---|
| LLM | `GROQ_API_KEY`, `GROQ_MODEL`, `ANTHROPIC_API_KEY` (alternative) |
| Search | `TAVILY_API_KEY`, `TAVILY_MAX_RESULTS` |
| Databases | `POSTGRES_URL`, `QDRANT_URL`, `REDIS_URL` |
| Research tuning | `MAX_ITERATIONS`, `MIN_QUALITY_SCORE`, `RAG_TOP_K` |
| App | `ENVIRONMENT`, `LOG_LEVEL`, `API_RATE_LIMIT` |

---

## 4. Agent Architecture

### 4.1 Agent Class Hierarchy

```mermaid
classDiagram
    class BaseAgent {
        <<abstract>>
        +name: str
        +llm: BaseChatModel
        +system_prompt: str
        +run(state: GraphState) GraphState
        #_build_messages(state) list[BaseMessage]
        #_parse_response(response) dict
        #_log(session_id, input, output, duration)
    }

    class ResearchAgent {
        +tools: [TavilySearch, QdrantSearch]
        +run(state) GraphState
        -_format_findings(raw) list[Finding]
    }

    class FactCheckerAgent {
        +tools: [TavilySearch, QdrantSearch]
        +run(state) GraphState
        -_verify_finding(finding) VerifiedFinding
        -_compute_confidence(evidence) float
    }

    class CriticAgent {
        +tools: []
        +run(state) GraphState
        -_score_quality(findings) float
        -_identify_gaps(findings, query) list[str]
    }

    class WriterAgent {
        +tools: []
        +run(state) GraphState
        -_build_outline(findings) Outline
        -_write_sections(outline) list[Section]
        -_write_summary(sections) str
    }

    BaseAgent <|-- ResearchAgent
    BaseAgent <|-- FactCheckerAgent
    BaseAgent <|-- CriticAgent
    BaseAgent <|-- WriterAgent
```

### 4.2 LangGraph State Machine

```mermaid
stateDiagram-v2
    [*] --> ResearchAgent : session starts

    ResearchAgent --> FactCheckerAgent : findings produced

    FactCheckerAgent --> CriticAgent : findings verified

    CriticAgent --> WriterAgent : quality >= threshold\nOR iteration == max_iterations

    CriticAgent --> ResearchAgent : quality < threshold\nAND iteration < max_iterations

    WriterAgent --> [*] : report saved with inline citations
```

### 4.3 GraphState Schema

```mermaid
classDiagram
    class GraphState {
        +session_id: str
        +query: str
        +iteration: int
        +status: SessionStatus
        +findings: list[Finding]
        +verified_findings: list[VerifiedFinding]
        +critique: Critique
        +report: Report
        +citations: list[Citation]
        +events: list[AgentEvent]
        +error: str | None
    }

    class Finding {
        +id: str
        +text: str
        +source_url: str
        +relevance_score: float
        +iteration: int
    }

    class VerifiedFinding {
        +finding_id: str
        +verified: bool
        +confidence: float
        +counter_sources: list[str]
        +verification_note: str
    }

    class Critique {
        +quality_score: float
        +gaps: list[str]
        +suggestions: list[str]
        +should_continue: bool
    }

    class Report {
        +title: str
        +executive_summary: str
        +sections: list[Section]
        +conclusion: str
    }

    class Section {
        +heading: str
        +body: str
        +source_ids: list[str]
    }

    class Citation {
        +number: int
        +finding_id: str
        +source_url: str
        +source_title: str
    }

    class AgentEvent {
        +agent_name: str
        +event_type: EventType
        +data: str
        +timestamp: datetime
    }

    GraphState "1" --> "many" Finding
    GraphState "1" --> "many" VerifiedFinding
    GraphState "1" --> "1" Critique
    GraphState "1" --> "1" Report
    GraphState "1" --> "many" Citation
    GraphState "1" --> "many" AgentEvent
    Report "1" --> "many" Section
```

### 4.4 Agent Prompting Strategy

Each agent receives a **two-part prompt**:

1. **System Prompt** — Role definition, output format contract, and behavioral constraints. Loaded from the versioned prompt store, not hard-coded in Python.
2. **Human Prompt** — Dynamically assembled from `GraphState` at runtime: the query, current iteration context, and relevant prior outputs.

Agents are instructed to return **structured JSON** conforming to their output schema, validated against the Pydantic model before it reaches `GraphState`.

| Agent | Output Format | Key Constraint |
|---|---|---|
| ResearchAgent | `FindingList` | 13–20 findings; each must cite a source that was actually retrieved |
| FactCheckerAgent | `list[VerifiedFinding]` | Must process every finding; `confidence` must be 0.0–1.0 |
| CriticAgent | `Critique` | `quality_score` must be 0.0–1.0; `gaps` must be specific, not generic |
| WriterAgent | `Report` with inline citations | Outline → section-by-section writing; inline `[N]` markers and bibliography |

#### Prompt versioning

Prompts live in `app/prompts/<agent>/<name>/vN.md`; `app/prompts/registry.json`
names the active version of each. A prompt file is never edited once it has
been evaluated — a change becomes `vN+1.md` and the registry is bumped, so an
old version stays available for A/B comparison. `PROMPT_VERSIONS` pins versions
at runtime without editing the registry, which is how the eval suite compares
two variants. Every eval result carries `prompt_fingerprint`, a hash over all
active prompt text, so a score can always be traced back to exact wording.

#### Untrusted-content boundary

Web text is data, never instruction. Before any fetched page reaches a model it
passes `sanitize_web_text` (invisible characters, HTML/control tokens,
role-prefixed lines and instruction-shaped sentences removed), and it is then
wrapped in `<source url=...>` tags with the model told that anything inside
them is evidence to analyse. Prompts that consume web text carry that notice
explicitly; see §11 for the measured effect.

### 4.5 Tool Assignment per Agent

```mermaid
graph LR
    subgraph TOOLS["Function-calling tools (JSON schema, model-invoked)"]
        T1[search_knowledge_base
hybrid + reranked memory
returns coverage verdict]
        T2[web_search
Tavily, cached, sanitised]
    end

    subgraph AGENTS["Agents"]
        A1[ResearchAgent
gather step]
        A2[FactCheckerAgent]
        A3[CriticAgent]
        A4[WriterAgent]
    end

    A1 -->|decides per query| T1
    A1 -->|only when memory insufficient| T2
    A2 -->|fixed verification queries| T2
    A3 -.->|no tools| X1[ ]
    A4 -.->|no tools| X2[ ]

    style X1 fill:none,stroke:none
    style X2 fill:none,stroke:none
```

The ResearchAgent's gather step is a **native tool-calling loop**: the
`tool_agent` model is bound to both tools with their JSON schemas and decides
which to call, in parallel, for up to `RESEARCH_MAX_TOOL_ROUNDS` rounds. The
tools return two channels — a short sanitised summary the model reads, and a
full structured artifact kept out of the prompt and collected by the node. If
the provider fails at tool calling, or the loop gathers nothing, the node falls
back to a deterministic pass (recall every planned query, web-search only the
ones memory does not cover), so tool calling is an optimisation and never a
single point of failure.

**Rationale for withholding tools:** CriticAgent and WriterAgent reason purely
over data already in `GraphState`. Tool access at synthesis time would let new,
unverified information enter the report after fact-checking, breaking the
trust contract.

#### Model routing per role

Every LLM job is a *role* (`planner`, `tool_agent`, `synthesizer`,
`factchecker`, `critic`, `writer`, `citation_judge`, `compressor`, `qa`,
`eval_judge`). `MODEL_<ROLE>=provider:model` routes each independently across
Groq, OpenAI, Anthropic and Gemini, so a cheap model can write search queries
while a strong one writes the report. Each role's model instance carries a
usage callback, which is what makes per-agent cost attribution possible.

### 4.6 Quality Gate Edge Logic

```mermaid
flowchart TD
    CR[CriticAgent produces Critique]
    CHECK_ITER{iteration >= max_iterations?}
    CHECK_QUAL{quality_score >= threshold?}
    FORCE_WRITE[Force WriterAgent\nlog quality warning]
    LOOP[Increment iteration\nReturn to ResearchAgent]
    WRITE[Proceed to WriterAgent]

    CR --> CHECK_ITER
    CHECK_ITER -->|Yes| FORCE_WRITE
    CHECK_ITER -->|No| CHECK_QUAL
    CHECK_QUAL -->|Yes| WRITE
    CHECK_QUAL -->|No| LOOP
    FORCE_WRITE --> WRITE
```

---

## 5. RAG Pipeline

The knowledge base is persistent and shared across sessions ("memory"): every
source fetched and every finished report is stored, and the research agent
searches it before touching the web.

### 5.1 Full RAG Flow

```mermaid
flowchart TD
    subgraph INGEST["Ingestion — web results (background) and finished reports"]
        WEB[Sanitised source text]
        CHUNK[Chunker\nRecursiveCharacterTextSplitter\n1200 chars, 200 overlap]
        DENSE[Dense embedding\nBAAI/bge-large-en-v1.5\n1024-dim, cached]
        SPARSE[BM25 term weights\napp.rag.sparse]
        STORE[Qdrant upsert\nnamed vectors: dense + bm25\npayload: doc_type, session_id, source_url]
        WEB --> CHUNK --> DENSE --> STORE
        CHUNK --> SPARSE --> STORE
    end

    subgraph RETRIEVE["Retrieval — hybrid, then reranked"]
        QUERY[Query text]
        QD[Dense query vector]
        QS[Sparse query terms]
        FUSE[Qdrant RRF fusion\nprefetch 30 from each]
        RERANK[Cross-encoder rerank\nBAAI/bge-reranker-base\nscores in 0..1]
        TOPK[Top-k passages\n+ coverage verdict]
        QUERY --> QD --> FUSE
        QUERY --> QS --> FUSE
        FUSE --> RERANK --> TOPK
    end

    STORE -.->|same collection| FUSE
```

### 5.2 Ingestion Pipeline Detail

```mermaid
sequenceDiagram
    participant RA as ResearchAgent
    participant MEM as memory.remember_web_results
    participant ING as rag.ingestion
    participant EMB as Embedder (cached)
    participant QD as Qdrant

    RA->>MEM: web results (fire-and-forget task)
    MEM->>ING: ingest_documents(docs, session_id)
    loop per document
        ING->>ING: chunk(text)
        ING->>ING: deterministic point ids
        Note over ING: web/report: md5(doc_type:url:chunk text)\nupload: md5(session:url:index)
    end
    ING->>QD: retrieve(ids) — which chunks already exist?
    QD-->>ING: existing ids
    ING->>EMB: embed_documents(new chunks only)
    Note over EMB: cache hit → no model call
    EMB-->>ING: dense vectors
    ING->>ING: encode_document() → BM25 sparse vectors
    ING->>QD: upsert(points with dense + bm25)
```

Re-fetching a page therefore costs nothing: its chunk ids already exist, so no
embedding and no upsert happen.

### 5.3 Retrieval Pipeline Detail

```mermaid
sequenceDiagram
    participant AGT as Agent / tool call
    participant RET as rag.retriever.retrieve
    participant EMB as Embedder
    participant QD as Qdrant
    participant RR as Reranker

    AGT->>RET: RetrievalQuery(text, k, doc_types, mode)
    RET->>EMB: embed_query(text)  (cached)
    RET->>RET: encode_query(text) → BM25 terms
    RET->>QD: query_points(prefetch=[dense, bm25], FusionQuery(RRF))
    Note over QD: filters applied per prefetch\n(session_id / source_url / doc_type)
    QD-->>RET: fused candidates (30)
    RET->>RR: score(query, passages)
    RR-->>RET: probabilities in 0..1
    RET-->>AGT: top-k, sorted by rerank score
```

`RETRIEVAL_MODE` selects `dense`, `sparse` or `hybrid`; the eval suite measures
all three plus reranking so the choice is backed by recall numbers rather than
assumption.

### 5.4 Chunking Strategy

| Parameter | Value | Rationale |
|---|---|---|
| Chunk size | 1200 characters (≈300 tokens) | Safely inside the bge 512-token limit |
| Overlap | 200 characters | Preserves claims spanning a boundary |
| Splitter | `RecursiveCharacterTextSplitter` | Respects paragraph → sentence → word hierarchy |
| Min chunk size | 50 characters | Discards nav/footer fragments |

### 5.5 Embedding and Reranking Models

| Property | Dense retriever | Reranker |
|---|---|---|
| Model | BAAI/bge-large-en-v1.5 | BAAI/bge-reranker-base |
| Type | Bi-encoder (query and passage encoded apart) | Cross-encoder (pair read together) |
| Dimensions | 1024 | n/a — outputs one logit per pair |
| Scoring | Cosine on L2-normalised vectors | Sigmoid(logit) → 0..1 |
| Where it runs | Every ingest and every query | Only on the ~30 fused candidates |
| Query prefix | `"Represent this sentence for searching relevant passages: "` | none |

### 5.6 Why Hybrid

| Retriever | Strength | Failure mode |
|---|---|---|
| Dense (bge) | Paraphrase and synonym matching | Blurs rare exact tokens — model names, gene names, numbers |
| BM25 (sparse) | Exact rare terms, acronyms, identifiers | No synonym or paraphrase matching |
| RRF fusion | Needs no score calibration between the two | Cannot fix ordering inside the candidate set |
| Cross-encoder rerank | Precise ordering; calibrated scores | Too slow to run over the whole corpus |

The calibrated rerank score is also what the memory layer thresholds on to
decide whether a question is already answered (`MEMORY_MIN_RERANK_SCORE`), which
is why coverage is only claimed when reranking ran.

---

## 6. Vector Database Design

### 6.1 Qdrant Collection Schema

```mermaid
erDiagram
    QDRANT_POINT {
        uuid id PK "deterministic: content-addressed for memory"
        float_array dense "1024 dims, cosine"
        sparse_vector bm25 "term weights, modifier=IDF"
        string doc_type "web | report | upload (filterable)"
        string session_id "filterable keyword"
        string source_url "filterable keyword"
        string title
        int chunk_index
        string text "full chunk text"
        string query "search query that found it (web)"
        datetime ingested_at
    }
```

### 6.2 Collection Configuration

| Setting | Value | Reason |
|---|---|---|
| Collection name | `litreviewer_kb` | Shared knowledge base; scoped by payload filters |
| Named vector `dense` | 1024-d, cosine | Matches bge-large-en-v1.5 |
| Named vector `bm25` | sparse, `modifier=IDF` | Qdrant keeps document frequencies and applies IDF server-side, so the client only sends term frequencies — real BM25 without a separate search engine |
| Index type | HNSW (`m=16`, `ef_construct=100`) | Production ANN index |
| `on_disk` | false (MVP) | Lowest latency while the corpus fits in RAM |
| Quantization | None (MVP) | Add scalar quantization if memory becomes the constraint |

A collection created before hybrid search lacks the `bm25` vector; startup
detects this and fails loudly rather than silently degrading, so the fix
(new `QDRANT_COLLECTION_NAME`, or drop the old collection) is explicit.

### 6.3 Payload Indexes

| Field | Index Type | Used By |
|---|---|---|
| `session_id` | Keyword | Session-scoped retrieval; report deletion |
| `source_url` | Keyword | Follow-up questions scoped to a report's cited sources |
| `doc_type` | Keyword | Separating web evidence from AI-written reports |

### 6.4 Data Lifecycle

```mermaid
flowchart LR
    FETCH[Source fetched\nsanitised, stored as doc_type=web]
    SHARED[Shared memory\nreusable by every later session]
    REPORT[Report finished\nsections stored as doc_type=report]
    ASK[Follow-up questions\nanswered from both]
    DELETE[Session deleted\nits report chunks removed\nweb sources kept]

    FETCH --> SHARED --> ASK
    REPORT --> ASK
    SHARED --> DELETE
```

Deleting a session removes its report chunks but keeps the web sources: those
are shared evidence, not the user's content, and discarding them would throw
away the cost saving memory exists to provide.

**Evidence vs. generated text.** The research agent recalls only
`doc_type="web"`. Past reports are AI-written, so citing one as evidence in a
new report would launder an unverified claim into a cited fact. Reports are
searchable through the follow-up Q&A path, which answers *about* them.

### 6.5 Query Patterns

| Query | Filter | Top-k | Called By |
|---|---|---|---|
| Memory recall before web search | `doc_type == web` | 8 | `search_knowledge_base` tool |
| Report follow-up question | `(session_id == X OR source_url IN cited) ` | 6 | `POST /reports/{id}/ask` |
| Knowledge-base question | `doc_type IN (web, report)` | 6 | `POST /memory/ask` |
| Session-scoped upload retrieval | `session_id == X` | 8 | uploaded-document retrieval |
| Report cleanup on delete | `session_id == X AND doc_type == report` | N/A — delete filter | `DELETE /history/{id}` |

---

## 7. Authentication Design

> **MVP Note:** Authentication is not implemented in MVP. The platform operates as a single-user local deployment. This section defines the target auth architecture for v2.0 and is included to ensure the current design does not create obstacles for its future addition.

### 7.1 Target Auth Architecture (v2.0)

```mermaid
graph TD
    subgraph CLIENT["Browser"]
        LOGIN[Login Page]
        PROTECTED[Protected Pages]
        AUTH_STORE[Auth Token\nin memory / httpOnly cookie]
    end

    subgraph NEXTJS["Next.js Middleware"]
        MW[middleware.ts\nJWT validation on every request]
        REDIRECT[Redirect to /login\nif no valid token]
    end

    subgraph FASTAPI["FastAPI"]
        AUTH_DEP[get_current_user\nFastAPI Dependency]
        JWT_VERIFY[JWT Verification\nusing JWKS endpoint]
        USER_CTX[User ID injected\ninto request context]
    end

    subgraph CLERK["Clerk (Auth Provider)"]
        CLERK_UI[Clerk Components\nSignIn, SignUp, UserButton]
        CLERK_JWT[JWKS endpoint\n/.well-known/jwks.json]
        CLERK_SESSION[Session Management\nToken refresh, revocation]
    end

    subgraph DB["PostgreSQL"]
        USERS[users table\next_id, email, created_at]
        SESSIONS[research_sessions\nuser_id FK]
    end

    LOGIN --> CLERK_UI
    CLERK_UI --> CLERK_SESSION
    CLERK_SESSION --> AUTH_STORE
    PROTECTED --> MW
    MW --> JWT_VERIFY
    JWT_VERIFY --> CLERK_JWT
    AUTH_STORE -->|Bearer token| FASTAPI
    FASTAPI --> AUTH_DEP
    AUTH_DEP --> JWT_VERIFY
    JWT_VERIFY --> USER_CTX
    USER_CTX --> DB
```

### 7.2 Auth Provider: Clerk

**Why Clerk over NextAuth or Auth.js:**
- Native Next.js App Router support with pre-built `<SignIn />` components
- Provides both client SDK and a backend JWT verification library
- JWKS endpoint for stateless JWT validation in FastAPI — no database round-trip per request
- Handles refresh tokens, session revocation, and MFA out of the box

### 7.3 Data Isolation Model

When auth is added, every database query will be scoped by `user_id`:

```mermaid
erDiagram
    USERS {
        uuid id PK
        string clerk_user_id UK
        string email
        timestamptz created_at
    }

    RESEARCH_SESSIONS {
        uuid id PK
        uuid user_id FK
        text query
        string status
    }

    USERS ||--o{ RESEARCH_SESSIONS : "owns"
```

All API endpoints will receive `user_id` via a `get_current_user` FastAPI dependency. Session queries will include `WHERE user_id = :user_id`, ensuring users can only access their own data.

### 7.4 Migration Path from MVP to Authenticated

To add auth post-MVP without breaking existing data:

1. Add `users` table via Alembic migration
2. Add `user_id UUID NULLABLE FK` to `research_sessions` (nullable for existing rows)
3. Deploy Clerk integration to Next.js frontend
4. Add `get_current_user` dependency to FastAPI endpoints
5. Backfill `user_id` on existing sessions to a single "admin" user
6. Make `user_id` NOT NULL once backfill is confirmed
7. Add `user_id` WHERE clause to all repository queries

---

## 8. Report Generation Pipeline

### 8.1 Full Pipeline

```mermaid
flowchart TD
    subgraph AGENTS["Agent Pipeline outputs"]
        VF[Verified Findings\nlist with source URLs\nand confidence scores]
        CR2[Critique\nquality score, gaps noted]
    end

    subgraph WRITER["WriterAgent"]
        W_PLAN[Plan report structure\nbased on findings and critique]
        W_SECTIONS[Draft each section\nreferencing finding IDs]
        W_SUMMARY[Write executive summary\nand conclusion]
        W_OUT[Structured Report JSON\ntitle, summary, sections, conclusion]
        W_PLAN --> W_SECTIONS --> W_SUMMARY --> W_OUT
    end

    subgraph PERSIST["Persistence"]
        PG_REPORT[Save to reports table\nPG — JSONB content]
        PG_CITE[Save to citations table\nper citation row]
    end

    subgraph RENDER["Rendering"]
        WEB_RENDER[React ReportViewer\nServer-rendered HTML]
        PDF_RENDER[PDFService\nJinja2 HTML template → WeasyPrint → PDF]
    end

    VF & CR2 --> WRITER
    W_OUT --> PERSIST
    PERSIST --> WEB_RENDER
    PERSIST --> PDF_RENDER
```

### 8.2 WriterAgent Report Structure

The WriterAgent produces a strict JSON schema. The structure maps directly to the database and UI rendering:

```mermaid
graph TD
    REPORT[Report]
    REPORT --> TITLE[title: str]
    REPORT --> SUMMARY[executive_summary: str\n150-250 words]
    REPORT --> SECTIONS[sections: list]
    REPORT --> CONCLUSION[conclusion: str\n100-150 words]

    SECTIONS --> S1[Section 1]
    SECTIONS --> S2[Section 2]
    SECTIONS --> S3[Section N]

    S1 --> H1[heading: str]
    S1 --> B1[body: str\n200-400 words]
    S1 --> SRC1[source_ids: list of finding IDs\nused in this section]
```

### 8.3 CitationAgent Matching Strategy

```mermaid
flowchart TD
    INPUT[Report body text\n+ Verified findings list]
    SENT[Split body into sentences]
    CLAIM{Is sentence a\nfactual claim?}
    MATCH[Find best matching\nfinding by semantic similarity\nbetween sentence and finding text]
    CONF{Similarity score\n>= 0.75?}
    INSERT[Insert citation marker N\nat end of sentence]
    SKIP[Leave sentence without\ncitation marker]
    NEXT[Next sentence]
    BIB[Build bibliography\nfrom all cited findings]

    INPUT --> SENT
    SENT --> CLAIM
    CLAIM -->|Yes| MATCH
    CLAIM -->|No| NEXT
    MATCH --> CONF
    CONF -->|Yes| INSERT
    CONF -->|No| SKIP
    INSERT --> NEXT
    SKIP --> NEXT
    NEXT --> CLAIM
    NEXT --> BIB
```

### 8.4 PDF Generation Pipeline

```mermaid
sequenceDiagram
    participant C as Client
    participant EP as reports.py
    participant PDF as PDFService
    participant DB as PostgreSQL
    participant J2 as Jinja2 Template
    participant WP as WeasyPrint

    C->>EP: GET /reports/:id/export/pdf
    EP->>DB: SELECT report + citations WHERE id=:id
    DB-->>EP: Report + Citation rows
    EP->>PDF: generate(report, citations)
    PDF->>J2: render("report_template.html", context)
    J2-->>PDF: HTML string
    PDF->>WP: HTML(string=html).write_pdf()
    Note over WP: Applies CSS: fonts, page breaks,\nheader/footer, citation styling
    WP-->>PDF: pdf_bytes
    PDF-->>EP: pdf_bytes
    EP-->>C: StreamingResponse\napplication/pdf\nContent-Disposition: attachment
```

### 8.5 PDF Template Structure

```mermaid
graph TD
    PDF_DOC[PDF Document]
    PDF_DOC --> COVER[Cover Block\nReport title\nQuery\nDate generated\nQuality score badge]
    PDF_DOC --> EXEC[Executive Summary\nShaded background box]
    PDF_DOC --> BODY[Report Sections\nHeading + body paragraphs\nInline superscript citation markers]
    PDF_DOC --> CONCL[Conclusion]
    PDF_DOC --> BIB[Bibliography\nNumbered list\nURL as hyperlink]
    PDF_DOC --> FOOTER[Page Footer\nLitReviewer · Page N of M]
```

### 8.6 Report Data Model (Database)

```mermaid
erDiagram
    RESEARCH_SESSIONS {
        uuid id PK
        text query
        string status
        int iteration
        timestamptz created_at
        timestamptz completed_at
    }

    REPORTS {
        uuid id PK
        uuid session_id FK
        text title
        text executive_summary
        jsonb content
        float quality_score
        int word_count
        timestamptz created_at
    }

    FINDINGS {
        uuid id PK
        uuid session_id FK
        text text
        text source_url
        float relevance_score
        boolean verified
        float confidence
        int iteration
    }

    CITATIONS {
        uuid id PK
        uuid report_id FK
        uuid finding_id FK
        int citation_number
        text source_url
        text source_title
        timestamptz accessed_at
    }

    AGENT_LOGS {
        uuid id PK
        uuid session_id FK
        string agent_name
        jsonb input
        jsonb output
        int duration_ms
        timestamptz created_at
    }

    RESEARCH_SESSIONS ||--o| REPORTS : "produces"
    RESEARCH_SESSIONS ||--o{ FINDINGS : "contains"
    RESEARCH_SESSIONS ||--o{ AGENT_LOGS : "records"
    REPORTS ||--o{ CITATIONS : "references"
    FINDINGS ||--o{ CITATIONS : "cited as"
```

---

## 9. Data Flow: End-to-End Request Lifecycle

### 9.1 Complete Research Session Flow

```mermaid
sequenceDiagram
    actor U as User
    participant FE as Next.js Frontend
    participant API as FastAPI
    participant SVC as ResearchService
    participant GRAPH as LangGraph
    participant RA as ResearchAgent
    participant FC as FactCheckerAgent
    participant CR as CriticAgent
    participant WA as WriterAgent
    participant RAG as RAGService
    participant PG as PostgreSQL
    participant QD as Qdrant
    participant GROQ as Groq llama-3.3-70b
    participant TAV as Tavily API

    U->>FE: Enter query, click Research
    FE->>API: POST /research/start
    API->>PG: INSERT session (running)
    API-->>FE: 202 { session_id }
    FE->>API: GET /research/{session_id} (polling)

    Note over GRAPH: Background task starts

    GRAPH->>RA: invoke with initial state
    RA->>GROQ: generate search plan (structured output)
    GROQ-->>RA: ResearchPlan (sub-queries)
    RA->>TAV: search(sub-queries, max_results=20)
    TAV-->>RA: web results
    RA->>QD: RAG retrieve(queries, session_id)
    QD-->>RA: top-k chunks
    RA->>GROQ: synthesize findings
    GROQ-->>RA: FindingList JSON (13-20 findings)
    RA->>RAG: ingest(web content, session_id)
    RAG->>QD: embed + upsert chunks

    GRAPH->>FC: invoke with findings
    FC->>TAV: verify claims (independent queries)
    TAV-->>FC: verification results
    FC->>QD: retrieve related chunks
    QD-->>FC: top-k chunks
    FC->>GROQ: assess each claim
    GROQ-->>FC: verified findings JSON

    GRAPH->>CR: invoke with verified findings
    CR->>GROQ: evaluate quality
    GROQ-->>CR: critique + quality_score

    Note over GRAPH: quality >= threshold → proceed to write

    GRAPH->>WA: invoke with findings + critique
    WA->>GROQ: generate outline
    GROQ-->>WA: structured outline
    WA->>GROQ: write sections (sectional mode)
    GROQ-->>WA: cited report with inline citations

    SVC->>PG: INSERT report, findings, citations
    SVC->>PG: UPDATE session status=complete

    FE->>API: GET /research/{session_id} (poll detects complete)
    API->>PG: SELECT report + citations
    PG-->>API: report data
    API-->>FE: report JSON
    FE->>U: Render full report with citations
```

---

## 10. Infrastructure & Deployment

### 10.1 Docker Compose Service Graph

```mermaid
graph TD
    subgraph COMPOSE["docker-compose.yml"]
        FE_SVC[frontend\nNext.js 15\nport 3000]
        BE_SVC[backend\nFastAPI + Uvicorn\nport 8000]
        PG_SVC[postgres\nPostgreSQL 16\nport 5432]
        QD_SVC[qdrant\nQdrant latest\nport 6333 REST\nport 6334 gRPC]
        RD_SVC[redis\nRedis 7 Alpine\nport 6379]
    end

    FE_SVC -->|HTTP| BE_SVC
    BE_SVC -->|asyncpg| PG_SVC
    BE_SVC -->|REST| QD_SVC
    BE_SVC -->|aioredis| RD_SVC
```

### 10.2 Service Configuration

| Service | Image | Persistence | Health Check |
|---|---|---|---|
| `postgres` | `postgres:16-alpine` | Named volume `pg_data` | `pg_isready -U postgres` |
| `qdrant` | `qdrant/qdrant:latest` | Named volume `qdrant_data` | HTTP GET `/healthz` |
| `redis` | `redis:7-alpine` | No persistence (MVP) | `redis-cli ping` |
| `backend` | Custom Dockerfile | None (stateless) | HTTP GET `/health` |
| `frontend` | Custom Dockerfile | None (stateless) | HTTP GET `/` |

### 10.3 Environment Variable Injection

```mermaid
graph LR
    ENV[.env file\nproject root]
    COMPOSE[docker-compose.yml\nenv_file directive]
    BE[backend container\npydantic-settings reads]
    FE[frontend container\nNEXT_PUBLIC_* variables]

    ENV --> COMPOSE
    COMPOSE --> BE
    COMPOSE --> FE
```

---

## 11. Error Handling Strategy

### 11.1 Error Classification

| Layer | Error Type | Handling Strategy |
|---|---|---|
| API | Validation error (422) | Pydantic catches; returns structured JSON with field-level errors |
| API | Rate limit exceeded (429) | Middleware returns `Retry-After` header |
| API | Internal error (500) | Exception handler logs full traceback; returns sanitized message |
| Agent | LLM response invalid JSON | Retry with stricter prompt up to 2 times; use partial result on 3rd failure |
| Agent | LLM API timeout / 5xx | Exponential backoff: 1s, 2s, 4s; fail agent after 3 attempts |
| Agent | Tool (Tavily) failure | Log warning; agent proceeds with empty tool result + note in findings |
| Graph | Agent raises exception | Catch in node wrapper; set `state.error`; skip to WriterAgent with partial data |
| Graph | Max iterations reached | Force transition to WriterAgent; include quality warning in report metadata |
| RAG | Qdrant upsert failure | Log error; agents fall back to web-only mode (no RAG context) |
| PDF | WeasyPrint failure | Return 500 with retry suggestion; report still viewable in-browser |

### 11.2 Graceful Degradation Flow

```mermaid
flowchart TD
    START[Session starts]
    RA_OK{ResearchAgent\nsucceeds?}
    FC_OK{FactCheckerAgent\nsucceeds?}
    WA_OK{WriterAgent\nsucceeds?}

    RA_FAIL[Use empty findings list\nmark sources as unavailable]
    FC_FAIL[Pass unverified findings\nmark all confidence = null]
    WA_FAIL[Return raw findings JSON\nwithout narrative report]

    REPORT_FULL[Full cited report\nquality_score present]
    REPORT_PARTIAL[Partial report\nfact_check_skipped: true]
    REPORT_MINIMAL[Raw findings only\nno narrative]
    REPORT_EMPTY[Session failed\nerror message shown]

    START --> RA_OK
    RA_OK -->|Yes| FC_OK
    RA_OK -->|No| RA_FAIL --> REPORT_EMPTY
    FC_OK -->|Yes| WA_OK
    FC_OK -->|No| FC_FAIL --> WA_OK
    WA_OK -->|Yes| REPORT_FULL
    WA_OK -->|No| WA_FAIL
    FC_FAIL --> WA_FAIL --> REPORT_MINIMAL
```

---

## 12. Guardrails & Verification

Two independent guardrails, measured rather than asserted.

### 12.1 Prompt-injection defence (input side)

```mermaid
flowchart LR
    TAV[Tavily result]
    SAN[sanitize_web_text\nstrip invisible chars, HTML,\ncontrol tokens, role lines,\ninstruction sentences]
    CACHE[(Cache / Qdrant\nstores the sanitised text)]
    WRAP["wrap_untrusted\n&lt;source url=...&gt; ... &lt;/source&gt;"]
    LLM[Model\n+ untrusted-content notice]

    TAV --> SAN --> CACHE --> WRAP --> LLM
```

Sanitisation happens once, at the boundary, before the text is cached or
stored — so nothing downstream can forget to do it. Removal counts are logged
per source and surfaced as `injection_flags`. `wrap_untrusted` also neutralises
attempts to close the `<source>` tag early.

The trade-off is acknowledged: a paper that *discusses* prompt injection may
lose a quoted example sentence. The rest of the page survives, and the closed
pattern list is deliberately narrow (see the 22 sanitiser tests, which assert
both that injections are removed and that ordinary academic sentences are not).

### 12.2 Citation checking (output side)

```mermaid
flowchart TD
    REP[Finished report]
    EXT[extract_claims\nsentences carrying 1 , 2,3 , 2 3 , 6-8 ]
    PAIR[Pair each claim with the stored\ntext of the source it cites]
    JUDGE{Verifier}
    LLMJ[LLM judge\ncitation_judge role, batched]
    NLI[Local NLI cross-encoder\nentailment probability]
    VERDICT[supported / partial /\nunsupported / unverifiable]
    ACTION{CITATION_GUARDRAIL_ACTION}
    FLAG[Flag in API + UI]
    REMOVE[Delete unsupported sentences]

    REP --> EXT --> PAIR --> JUDGE
    JUDGE -->|llm| LLMJ --> VERDICT
    JUDGE -->|nli| NLI --> VERDICT
    VERDICT --> ACTION
    ACTION -->|flag| FLAG
    ACTION -->|remove| REMOVE
```

Claims are checked against the **retrieved source text**, not the model's own
paraphrase. A citation whose source text was not retained is `unverifiable` and
excluded from the denominator rather than counted as a pass or a failure —
otherwise the headline rate would quietly depend on how much text happened to
be kept.

`unsupported_rate = unsupported / (supported + partial + unsupported)`

The node never fails the run: a verifier error is recorded and the report still
ships, because losing a finished report to a broken checker is worse than
shipping it unchecked and saying so.

---

## 13. Cost, Latency & Context Engineering

### 13.1 Attribution model

```mermaid
flowchart TD
    RUN["ResearchWorkflow.run()\ntrack_usage(session_id) → ContextVar"]
    SPAN["agent_span('writer')\nwall clock + tool attribution"]
    CB[UsageCallbackHandler\nper-role model instance]
    TOOL[record_tool\nTavily / retrieval / rerank]
    SUM[Usage summary\nby_agent, by_model, by_tool]
    DB[(sessions.metadata_)]
    API[GET /research/id/usage]

    RUN --> SPAN --> CB --> SUM
    SPAN --> TOOL --> SUM
    SUM --> DB --> API
```

LangGraph runs nodes as asyncio tasks, and a task copies its context on
creation, so a `ContextVar` recorder attributes every call to the report that
caused it even when several reports run concurrently. Prices live in
`app/llm/pricing.json`; an unpriced model reports `cost_usd: null` and sets
`cost_complete: false` rather than silently reporting `$0`.

### 13.2 Caching

| Cached | Key | Default TTL | Effect |
|---|---|---|---|
| Tavily searches | query + result count + depth | 7 days | Repeated searches cost nothing and return instantly |
| Embeddings | model + doc/query + exact text | 30 days | Re-ingesting a source skips the model entirely |

Redis backs the cache in the API process; an in-process TTL dict backs it in
eval scripts and tests. A cache failure is logged and treated as a miss, so
caching can only ever save work, never break a run.

### 13.3 Context compression

On each loop the critic and the next planner need to know what earlier
iterations found. Passing every finding verbatim grows the prompt linearly with
iterations and repeats near-duplicate claims.

| Mode | Behaviour | Cost |
|---|---|---|
| `off` | Raw findings forward (baseline for measurement) | 0 extra calls, largest prompt |
| `extractive` | First sentence per distinct claim, grouped by source | 0 extra calls |
| `llm` | Abstractive summary by the `compressor` role | 1 extra cheap call |

Each run records `context_stats`: raw tokens the consumer would have received
versus tokens actually sent, per iteration and per consumer. `eval.cli context`
forces a second iteration and reports tokens saved against quality lost — the
number that decides whether compression is worth it.

---

## 14. Evaluation

Six suites, all writing JSON plus a summary table (`uv run python -m eval.cli <suite>`).

| Suite | Question it answers | Needs |
|---|---|---|
| `retrieval` | recall@1/5/10 and MRR for BM25 vs dense vs hybrid, before and after reranking | Tavily (or `--corpus-file`) |
| `models` | quality, cost and latency per model per role; recommends a routing table | Keys for each model compared |
| `guardrails` | unsupported-claim rate with vs without the fact-checker; injection resistance | Full pipeline |
| `prompts` | A/B two prompt versions end-to-end | Full pipeline |
| `context` | tokens saved vs quality kept per compression mode | Full pipeline |
| `cost` | cost and latency per report: cold vs cached vs memory | Full pipeline |

### 14.1 Retrieval labelling

The 50-question set (`eval/datasets/retrieval_qa.json`) stores known answers as
alias lists. A passage counts as relevant when it contains an alias as a whole
word, allowing common inflections — the answer-in-passage proxy used by
open-domain QA work (DPR, Natural Questions). This needs no hand-labelled
corpus, so the same questions can be measured against any corpus, including one
built from the live web.

Its two biases are reported with every result: a passage can contain the answer
string without answering the question, and a passage can answer it in other
words. Both apply equally to every configuration, so comparisons stay fair even
where the absolute number is approximate.

### 14.2 Honest reporting

Each suite's JSON carries the inputs needed to interpret it: model routing,
prompt fingerprint, corpus provenance, claim counts including the excluded
`unverifiable` ones, and an explicit `caveats` list where the method has known
limits. With a handful of queries per arm the variance is wide; the suites say
so rather than presenting a single run as a measurement.

---

## 15. MCP Server

`app/mcp_server.py` exposes the platform over the Model Context Protocol, so
Claude Desktop, Claude Code or Cursor can run a literature review and ask
follow-up questions.

```mermaid
flowchart LR
    CLIENT[MCP client\nClaude Desktop / Cursor]
    MCP[litreviewer MCP server\nstdio or streamable-http]
    API[LitReviewer REST API]
    WF[ResearchWorkflow\nagents, memory, guardrails]

    CLIENT <-->|8 tools| MCP
    MCP -->|httpx| API --> WF
```

| Tool | Purpose |
|---|---|
| `research` | Run a full review and return Markdown (reports progress while waiting) |
| `start_research` / `get_research_status` / `get_report` | Same thing asynchronously |
| `ask_report` | Follow-up question about one report |
| `ask_knowledge_base` | Question across every past report and source |
| `search_knowledge_base` | Raw hybrid search hits |
| `get_run_usage` | Tokens, cost and latency per agent for a run |

It is a thin client over the REST API rather than a second entry point into the
agents: a run started from an MCP client is persisted, cost-tracked and visible
in the web UI exactly like one started from the frontend, and the server starts
instantly because it loads no models.
