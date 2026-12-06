"use client";

import { useState } from "react";
import { CornerDownLeft, Loader2, Sparkles } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { askKnowledgeBase, askReport } from "@/lib/api";
import { cn } from "@/lib/utils";
import type { AskAnswer } from "@/lib/types";

type Scope = "report" | "memory";

/**
 * Follow-up questions about a finished report.
 *
 * "This report" retrieves from the report's own sections plus the sources it
 * cited; "Everything researched" searches the whole knowledge base — every
 * source fetched and every report written in earlier sessions.  Answers are
 * generated only from retrieved passages and carry [n] citations to them.
 */
export function FollowUpPanel({ reportId }: { reportId: string }) {
  const [question, setQuestion] = useState("");
  const [scope, setScope] = useState<Scope>("report");
  const [history, setHistory] = useState<AskAnswer[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit() {
    const trimmed = question.trim();
    if (trimmed.length < 3 || loading) return;
    setLoading(true);
    setError(null);
    try {
      const answer =
        scope === "report" ? await askReport(reportId, trimmed) : await askKnowledgeBase(trimmed);
      setHistory((prev) => [answer, ...prev]);
      setQuestion("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not answer that question.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="space-y-3">
      <div className="flex items-center gap-2">
        <h2 className="text-base font-semibold tracking-tight">Ask a follow-up</h2>
        <Sparkles className="h-3.5 w-3.5 text-muted-foreground" />
      </div>

      <div className="flex gap-1 text-xs">
        {(
          [
            ["report", "This report"],
            ["memory", "Everything researched"],
          ] as const
        ).map(([value, label]) => (
          <button
            key={value}
            type="button"
            onClick={() => setScope(value)}
            className={cn(
              "rounded-full border px-3 py-1 transition-colors",
              scope === value
                ? "border-primary bg-primary text-primary-foreground"
                : "border-border text-muted-foreground hover:bg-muted",
            )}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="space-y-2">
        <Textarea
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
              e.preventDefault();
              void submit();
            }
          }}
          placeholder={
            scope === "report"
              ? "e.g. Which paper reported the lowest error rate, and on what hardware?"
              : "e.g. What have earlier reviews said about qLDPC codes?"
          }
          rows={2}
          className="text-sm"
        />
        <div className="flex items-center justify-between">
          <p className="text-[11px] text-muted-foreground">
            Answered only from stored passages, with [n] citations. ⌘/Ctrl + Enter to send.
          </p>
          <Button size="sm" onClick={() => void submit()} disabled={loading || question.trim().length < 3}>
            {loading ? (
              <>
                <Loader2 className="mr-1 h-3.5 w-3.5 animate-spin" /> Asking
              </>
            ) : (
              <>
                Ask <CornerDownLeft className="ml-1 h-3.5 w-3.5" />
              </>
            )}
          </Button>
        </div>
      </div>

      {error && <p className="text-xs text-red-600">{error}</p>}

      {history.length > 0 && (
        <ul className="space-y-4">
          {history.map((item, i) => (
            <li key={i} className="space-y-2 rounded-lg border bg-muted/20 p-4">
              <p className="text-xs font-semibold text-foreground">{item.question}</p>
              <p className="whitespace-pre-line text-sm leading-7 text-foreground/90">{item.answer}</p>
              <details className="text-[11px] text-muted-foreground">
                <summary className="cursor-pointer select-none">
                  {item.sources.filter((s) => s.cited).length || item.sources.length} passage
                  {item.sources.length !== 1 ? "s" : ""} used · {item.model}
                </summary>
                <ul className="mt-2 space-y-1.5">
                  {item.sources.map((source) => (
                    <li key={source.number} className="flex items-start gap-2">
                      <span className="shrink-0 font-semibold">[{source.number}]</span>
                      <div className="min-w-0 space-y-0.5">
                        <div className="flex items-center gap-1.5">
                          {source.source_url.startsWith("report://") ? (
                            <span className="truncate">{source.title || "earlier report"}</span>
                          ) : (
                            <a
                              href={source.source_url}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="truncate text-primary underline underline-offset-2"
                            >
                              {source.source_url}
                            </a>
                          )}
                          <Badge variant="secondary" className="shrink-0 text-[9px]">
                            {source.doc_type}
                          </Badge>
                          {source.cited && (
                            <Badge variant="secondary" className="shrink-0 bg-emerald-100 text-[9px] text-emerald-700">
                              cited
                            </Badge>
                          )}
                        </div>
                        <p className="line-clamp-2">{source.snippet}</p>
                      </div>
                    </li>
                  ))}
                </ul>
              </details>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
