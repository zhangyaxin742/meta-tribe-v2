import path from "node:path";

import {
  artifactManifest,
  listDirectoryNames,
  readJson,
  readMetrics,
  RUNS_DIR,
  safeRunDir
} from "./localStore.ts";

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
    job,
    metrics,
    latest_metric: latestMetric,
    artifacts
  };
}

export async function readRuns() {
  const names = await listDirectoryNames(RUNS_DIR);
  const runs = await Promise.all(names.map((name) => readRun(name)));
  return runs.sort((a, b) => (a.run_id < b.run_id ? 1 : -1));
}
