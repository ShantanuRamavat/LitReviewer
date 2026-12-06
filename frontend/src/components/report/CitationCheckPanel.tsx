"use client";

import { useState } from "react";
import { AlertTriangle, CheckCircle2, ChevronDown, CircleDollarSign, HelpCircle } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
import type { CitationCheck, RunUsage } from "@/lib/types";

/**
 * Trust strip shown above a report: what fraction of cited claims the
 * guardrail could verify against the source, and what the run cost.
 *
 * Every cited sentence was re-read against the text of the source it cites.
 * "Unverifiable" means the source text was not retained for that citation —
 * it is reported separately rather than counted as a failure.
 */
export function CitationCheckPanel({
  check,
  usage,
}: {
  check?: CitationCheck | null;
  usage?: RunUsage | null;
}) {
  const [open, setOpen] = useState(false);

  if (!check && !usage) return null;
  if (check?.error) {
    return (
      <p className="text-xs text-muted-foreground">
        Citation check did not run for this report ({check.error}).
      </p>
    );
  }

  const flagged = check
    ? check.claims.filter((c) => c.verdict === "unsupported" || c.verdict === "partial")
    : [];
  const supportedPct = check && check.checked > 0 ? check.supported / check.checked : null;

  return (
    <div className="rounded-lg border bg-muted/30">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 px-4 py-3 text-xs">
        {check && check.checked > 0 && (
          <span className="inline-flex items-center gap-1.5 font-medium">
            {supportedPct !== null && supportedPct >= 0.9 ? (
              <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
            ) : (
              <AlertTriangle className="h-3.5 w-3.5 text-amber-600" />
            )}
            {check.supported}/{check.checked} cited claims supported by their source
            <span className="text-muted-foreground">
              ({(check.unsupported_rate * 100).toFixed(0)}% unsupported, {check.method} check)
            </span>
          </span>
        )}

        {check && check.unverifiable > 0 && (
          <span className="inline-flex items-center gap-1 text-muted-foreground">
            <HelpCircle className="h-3.5 w-3.5" />
            {check.unverifiable} not checkable
          </span>
        )}

        {check && check.removed_sentences > 0 && (
          <Badge variant="secondary" className="text-[10px]">
            {check.removed_sentences} unsupported sentence
            {check.removed_sentences !== 1 ? "s" : ""} removed
          </Badge>
        )}

        {usage && (
          <span className="inline-flex items-center gap-1 text-muted-foreground">
            <CircleDollarSign className="h-3.5 w-3.5" />
            {usage.total_cost_usd !== null
              ? `$${usage.total_cost_usd.toFixed(4)}`
              : "cost n/a"}
            {" · "}
            {((usage.input_tokens + usage.output_tokens) / 1000).toFixed(1)}k tokens
            {" · "}
            {Math.round(usage.wall_seconds)}s
            {usage.cache_hits > 0 && ` · ${usage.cache_hits} cache hits`}
          </span>
        )}

        {flagged.length > 0 && (
          <button
            type="button"
            onClick={() => setOpen((v) => !v)}
            className="ml-auto inline-flex items-center gap-1 font-medium text-primary hover:underline"
          >
            {open ? "Hide" : "Show"} {flagged.length} flagged claim
            {flagged.length !== 1 ? "s" : ""}
            <ChevronDown className={cn("h-3.5 w-3.5 transition-transform", open && "rotate-180")} />
          </button>
        )}
      </div>

      {open && flagged.length > 0 && (
        <ul className="divide-y border-t">
          {flagged.map((claim) => (
            <li key={claim.id} className="space-y-1 px-4 py-3">
              <div className="flex items-center gap-2">
                <Badge
                  variant="secondary"
                  className={cn(
                    "text-[10px]",
                    claim.verdict === "unsupported"
                      ? "bg-red-100 text-red-700"
                      : "bg-amber-100 text-amber-700",
                  )}
                >
                  {claim.verdict}
                </Badge>
                <span className="text-[10px] uppercase tracking-wide text-muted-foreground">
                  {claim.section} · cites [{claim.citations.join(", ")}]
                </span>
              </div>
              <p className="text-xs leading-6 text-foreground/90">{claim.sentence}</p>
              {claim.reason && (
                <p className="text-[11px] text-muted-foreground">Checker: {claim.reason}</p>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
