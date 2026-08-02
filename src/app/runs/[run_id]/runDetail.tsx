"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";

import { errorMessage } from "@/lib/apiResponse";

type Metric = {
  epoch?: number;
  split?: string;
  mse?: number;
  pearson?: number;
};

type Artifact = { name: string; size: number; updated_at: string };

type Run = {
  run_id: string;
  status: string;
  summary: {
    data_source?: string;
    features_source?: string;
    validated_on_real_fmri?: boolean;
    warnings?: string[];
    error?: { message?: string };
    model?: Record<string, unknown>;
    metrics?: Record<string, unknown>;
  } | null;
  job: { error?: { message?: string } } | null;
  metrics: Metric[];
  artifacts: Artifact[];
};

function formatValue(value: unknown) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(4) : "-";
}

function metricPoints(metrics: Metric[]) {
  const values = metrics
    .filter((metric) => metric.split === "val" && typeof metric.mse === "number")
    .map((metric) => metric.mse as number);
  if (!values.length) return "";
  const minimum = Math.min(...values);
  const maximum = Math.max(...values);
  const range = maximum - minimum || 1;
  return values
    .map((value, index) => {
      const x = values.length === 1 ? 300 : 12 + (index / (values.length - 1)) * 576;
      const y = 158 - ((value - minimum) / range) * 136;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

export default function RunDetail({ runId }: { runId: string }) {
  const [run, setRun] = useState<Run | null>(null);
  const [error, setError] = useState("");

  const refresh = useCallback(async () => {
    const response = await fetch(`/api/runs/${encodeURIComponent(runId)}`, { cache: "no-store" });
    const payload = await response.json();
    if (!response.ok) throw new Error(errorMessage(payload, "Run could not be read."));
    setRun(payload.run as Run);
    setError("");
  }, [runId]);

  useEffect(() => {
    refresh().catch((reason) => setError(reason instanceof Error ? reason.message : String(reason)));
  }, [refresh]);

  useEffect(() => {
    if (run?.status !== "pending" && run?.status !== "running") return;
    const timer = window.setInterval(() => {
      refresh().catch((reason) => setError(reason instanceof Error ? reason.message : String(reason)));
    }, 1500);
    return () => window.clearInterval(timer);
  }, [refresh, run?.status]);

  const points = useMemo(() => metricPoints(run?.metrics ?? []), [run?.metrics]);
  const finalMetrics = run?.summary?.metrics ?? {};
  const failure = run?.summary?.error?.message ?? run?.job?.error?.message;

  return (
    <main className="shell">
      <p><Link href="/">← All runs</Link></p>
      <header className="topbar">
        <div>
          <p className="eyebrow">BrainEncoder-0 run</p>
          <h1>{runId}</h1>
          <p className="muted">Synthetic pipeline inspection and local artifacts.</p>
        </div>
        <span className={`status ${run?.status ?? "pending"}`}>{run?.status ?? "loading"}</span>
      </header>

      <section className="warning">
        Synthetic placeholder features only. This is not a real or personal fMRI prediction.
      </section>
      {error ? <div className="error section-gap">{error}</div> : null}
      {failure ? <div className="error section-gap">Run failed: {failure}</div> : null}

      {!run ? (
        <section className="panel section-gap"><p className="muted">Loading run…</p></section>
      ) : (
        <div className="detail-stack section-gap">
          <section className="panel">
            <h2>Result</h2>
            <div className="metric-grid">
              <div className="metric"><span className="muted">Final MSE</span><strong>{formatValue(finalMetrics.final_val_mse)}</strong></div>
              <div className="metric"><span className="muted">Final Pearson</span><strong>{formatValue(finalMetrics.final_val_pearson)}</strong></div>
              <div className="metric"><span className="muted">Real fMRI validated</span><strong>{run.summary?.validated_on_real_fmri ? "Yes" : "No"}</strong></div>
            </div>
          </section>

          <section className="panel">
            <h2>Validation MSE</h2>
            {points ? (
              <svg className="chart" role="img" aria-label="Validation MSE by epoch" viewBox="0 0 600 180">
                <polyline fill="none" stroke="var(--accent)" strokeWidth="3" points={points} />
              </svg>
            ) : <p className="muted">Metrics will appear after the first epoch.</p>}
          </section>

          <section className="panel">
            <h2>Model contract</h2>
            <dl className="definition-grid">
              {Object.entries(run.summary?.model ?? {}).map(([key, value]) => (
                <div key={key}><dt>{key.replaceAll("_", " ")}</dt><dd>{Array.isArray(value) ? value.join(", ") : String(value)}</dd></div>
              ))}
            </dl>
          </section>

          <section className="panel">
            <h2>Artifacts</h2>
            {!run.artifacts.length ? <p className="muted">No downloadable artifacts yet.</p> : (
              <ul className="artifact-list">
                {run.artifacts.map((artifact) => (
                  <li key={artifact.name}>
                    <a href={`/api/runs/${encodeURIComponent(runId)}/artifacts/${artifact.name.split("/").map(encodeURIComponent).join("/")}`}>
                      <span>{artifact.name}</span><span className="muted">{artifact.size.toLocaleString()} bytes</span>
                    </a>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </div>
      )}
    </main>
  );
}
