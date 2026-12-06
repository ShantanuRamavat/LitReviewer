/**
 * TypeScript types mirroring the backend Pydantic schemas.
 * Keep in sync with app/agents/writer/schemas.py and app/graph/state.py.
 */

// ---------------------------------------------------------------------------
// Report types
// ---------------------------------------------------------------------------

export interface BodySection {
  heading: string;
  body: string;
  citation_numbers: number[];
}

export interface PhDAnnotations {
  state_of_art_analysis: string;
  future_possibilities: string;
  topic_overlap_and_inform: string;
  novelty_assessment: string;
  current_researchers: string;
}

export interface ReportContent {
  body_sections: BodySection[];
  synthesis: string;
  conclusion: string;
  phd_annotations?: PhDAnnotations | null;
}

export interface MemoryHit {
  text: string;
  source_url: string;
  title: string;
  doc_type: string;
  score: number;
  rerank_score?: number | null;
}

export interface ReportCitation {
  number: number;
  source_url: string;
  source_type: "rag" | "web";
}

/** One cited sentence, checked against the source it cites. */
export interface ClaimVerdict {
  id: number;
  section: string;
  sentence: string;
  citations: number[];
  verdict: "supported" | "partial" | "unsupported" | "unverifiable";
  reason: string;
  score?: number | null;
}

/** Result of the citation guardrail (null when the check is disabled). */
export interface CitationCheck {
  method: string;
  total_claims: number;
  checked: number;
  supported: number;
  partial: number;
  unsupported: number;
  unverifiable: number;
  removed_sentences: number;
  unsupported_rate: number;
  partial_rate: number;
  claims: ClaimVerdict[];
  error?: string;
}

/** Tokens, dollars and seconds for one run (from the usage recorder). */
export interface RunUsage {
  total_cost_usd: number | null;
  llm_cost_usd: number | null;
  tool_cost_usd: number | null;
  cost_complete: boolean;
  input_tokens: number;
  output_tokens: number;
  llm_calls: number;
  tool_calls: number;
  cache_hits: number;
  wall_seconds: number;
  by_agent: Record<string, Record<string, number>>;
  by_model: Record<string, Record<string, number>>;
  by_tool: Record<string, Record<string, number>>;
}

/** Shape returned by GET /api/v1/reports/:id */
export interface WorkflowOutput {
  id: string;
  session_id: string;
  title: string;
  introduction: string;
  content: ReportContent;
  word_count: number;
  quality_score?: number;
  citations: ReportCitation[];
  created_at: string;
  citation_check?: CitationCheck | null;
  usage?: RunUsage | null;
}

/** A passage the follow-up answer drew on. */
export interface AnswerSource {
  number: number;
  source_url: string;
  title: string;
  doc_type: string;
  score: number;
  cited: boolean;
  snippet: string;
}

/** Response from POST /reports/:id/ask and POST /memory/ask. */
export interface AskAnswer {
  question: string;
  answer: string;
  sources: AnswerSource[];
  model: string;
  prompt_version: string;
}

// ---------------------------------------------------------------------------
// Resource discovery types (drives the flowchart)
// ---------------------------------------------------------------------------

export interface ConsultedResource {
  id: string;
  url: string;
  title: string;
  source_type: "web" | "rag";
  status: "discovering" | "evaluating" | "accepted" | "rejected";
  relevance_score?: number;
}

export interface AgentLogEntry {
  id: string;
  agent: "researcher" | "writer" | "critic" | "system";
  message: string;
}

// ---------------------------------------------------------------------------
// Workflow / session types
// ---------------------------------------------------------------------------

export interface ResearchSession {
  session_id: string;
  query: string;
  status: "running" | "complete" | "failed";
  report_id?: string;
  error?: string | null;
  created_at: string;
  completed_at?: string;
}

// ---------------------------------------------------------------------------
// UI state
// ---------------------------------------------------------------------------

export type ResearchMode = "general" | "phd";

export type AgentStep = {
  name: string;
  label: string;
  status: "pending" | "running" | "complete" | "failed";
};

export type ResearchPhase =
  | { kind: "idle" }
  | {
      kind: "running";
      query: string;
      mode: ResearchMode;
      startedAt: number;
      steps: AgentStep[];
      resources: ConsultedResource[];
      agentLog: AgentLogEntry[];
    }
  | {
      kind: "complete";
      query: string;
      mode: ResearchMode;
      output: WorkflowOutput;
      steps: AgentStep[];
      resources: ConsultedResource[];
      agentLog: AgentLogEntry[];
    }
  | { kind: "error"; query: string; message: string };
