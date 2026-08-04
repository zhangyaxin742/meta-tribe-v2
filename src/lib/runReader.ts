import path from "node:path";

import {
  artifactManifest,
  listDirectoryNames,
  readJson,
  readLastMetric,
  readMetrics,
  RUNS_DIR,
  safeRunDir,
  type JsonObject
} from "./localStore.ts";

/** Caps the dashboard list so an accumulating runs/ directory cannot unbound the poll. */
export const RUN_LIST_LIMIT = 50;

/**
 * Fields of job.json that may reach the browser.
 *
 * An explicit projection rather than a passthrough, so an internal field added
 * later cannot leak by default.
 */
function publicJob(job: JsonObject | null) {
  if (!job) return null;
  const error = job.error as { code?: unknown; message?: unknown } | undefined;
  return {
    status: job.status ?? null,
    backend: job.backend ?? null,
    created_at: job.created_at ?? null,
    started_at: job.started_at ?? null,
    completed_at: job.completed_at ?? null,
    exit_code: job.exit_code ?? null,
    error: error ? { code: error.code ?? null, message: error.message ?? null } : null
  };
}

export async function readRun(runId: string) {
  const runDir = safeRunDir(runId);
  const [summary, job, metrics, artifacts] = await Promise.all([
    readJson(path.join(runDir, "summary.json")),
    readJson(path.join(runDir, "job.json")),
    readMetrics(runDir),
    artifactManifest(runDir)
  ]);
  const latestMetric = metrics.length ? metrics[metrics.length - 1] : null;
  return {
    run_id: runId,
    status: String(summary?.status ?? job?.status ?? "pending"),
    summary,
    job: publicJob(job),
    metrics,
    latest_metric: latestMetric,
    artifacts
  };
}

/**
 * The dashboard list projection.
 *
 * Keeps the live progress metric the table renders, but drops the full metrics
 * array and the six artifact stat calls readRun performed for every run on a
 * 2500 ms poll.
 */
export async function readRunSummary(runId: string) {
  const runDir = safeRunDir(runId);
  const [summary, job, latestMetric] = await Promise.all([
    readJson(path.join(runDir, "summary.json")),
    readJson(path.join(runDir, "job.json")),
    readLastMetric(runDir)
  ]);
  return {
    run_id: runId,
    status: String(summary?.status ?? job?.status ?? "pending"),
    summary,
    job: publicJob(job),
    latest_metric: latestMetric
  };
}

export async function readRuns() {
  // Run ids are timestamp-prefixed, so a lexical sort is newest-first and the
  // cap can be applied before any file is opened.
  const names = (await listDirectoryNames(RUNS_DIR))
    .sort((a, b) => (a < b ? 1 : -1))
    .slice(0, RUN_LIST_LIMIT);
  return Promise.all(names.map((name) => readRunSummary(name)));
}
