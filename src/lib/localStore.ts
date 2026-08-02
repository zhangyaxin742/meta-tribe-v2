import { randomUUID } from "node:crypto";
import { promises as fs } from "node:fs";
import path from "node:path";

import { UnsafePathError } from "./apiErrors.ts";

// This module reads and writes the local run store, so it must never reach a
// client bundle. next.config.mjs pins outputFileTracingRoot, which is what
// actually scopes the build trace; a turbopackIgnore pragma would not, since
// it only applies to dynamic import().
if (typeof window !== "undefined") {
  throw new Error("localStore is server-only.");
}

// Each runtime directory is joined to a literal subfolder in one expression.
// Deriving them from a bare path.resolve(process.cwd()) left the build tracer
// unable to scope the read, so it traced the entire project.
export const ROOT_DIR = process.cwd();
export const UPLOADS_DIR = path.join(process.cwd(), "uploads");
export const RUNS_DIR = path.join(process.cwd(), "runs");

export type JsonObject = Record<string, unknown>;

export async function ensureLocalDirs() {
  await fs.mkdir(UPLOADS_DIR, { recursive: true });
  await fs.mkdir(RUNS_DIR, { recursive: true });
}

export function assertSafeId(value: string, code: "invalid_run_id" | "invalid_upload_id") {
  if (!/^[a-zA-Z0-9_-]+$/.test(value)) {
    throw new UnsafePathError(code);
  }
}

export function safeUploadDir(uploadId: string) {
  assertSafeId(uploadId, "invalid_upload_id");
  return path.join(UPLOADS_DIR, uploadId);
}

export function safeRunDir(runId: string) {
  assertSafeId(runId, "invalid_run_id");
  return path.join(RUNS_DIR, runId);
}

/**
 * The only run files a client may download.
 *
 * launch-config.json holds absolute host paths and stdout/stderr.log hold
 * interpreter tracebacks, so serving the whole run directory leaked the same
 * detail the error allowlist exists to withhold.
 */
export const RUN_ARTIFACTS = [
  // Synthetic pipeline.
  "config.resolved.yaml",
  "metrics.jsonl",
  "summary.json",
  "eval_summary.json",
  "checkpoints/final.pt",
  "predictions/synthetic_eval.npz",
  // Worker-owned backends. predictions.f32 is served by its own range-capable
  // route instead, since the renderer fetches it a timestep at a time.
  "manifest.json",
  "progress.jsonl",
  "predictions.npz"
] as const;

export type RunArtifactName = (typeof RUN_ARTIFACTS)[number];

function isAllowedSegment(segment: string) {
  if (!segment || segment === "." || segment === "..") return false;
  // Reject separators explicitly rather than relying on path.resolve, whose
  // treatment of "\" differs between Windows and Linux.
  return !/[/\\:\0]/.test(segment);
}

/**
 * Throws on a malformed path and returns null for a well-formed name that is
 * simply not served. The caller answers 404 for the latter, so the response
 * does not confirm whether an unlisted file exists.
 */
export function resolveArtifactName(artifactPath: string[]): RunArtifactName | null {
  if (!artifactPath.length || !artifactPath.every(isAllowedSegment)) {
    throw new UnsafePathError("invalid_artifact_path");
  }
  const name = artifactPath.join("/");
  return (RUN_ARTIFACTS as readonly string[]).includes(name) ? (name as RunArtifactName) : null;
}

export function safeArtifactPath(runId: string, artifactPath: string[]) {
  const base = safeRunDir(runId);
  const name = resolveArtifactName(artifactPath);
  return name === null ? null : path.join(base, ...name.split("/"));
}

export async function readJson<T = JsonObject>(filePath: string): Promise<T | null> {
  try {
    const text = await fs.readFile(filePath, "utf-8");
    return JSON.parse(text) as T;
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code === "ENOENT") return null;
    throw error;
  }
}

export async function writeJson(filePath: string, payload: unknown) {
  // The temp name must be unique per call: a pid-only suffix let two
  // concurrent writes to the same path interleave and truncate each other.
  const temporaryPath = `${filePath}.${process.pid}.${randomUUID()}.tmp`;
  try {
    await fs.writeFile(temporaryPath, JSON.stringify(payload, null, 2), "utf-8");
    await fs.rename(temporaryPath, filePath);
  } catch (error) {
    await fs.rm(temporaryPath, { force: true }).catch(() => {});
    throw error;
  }
}

export async function pathIsFile(filePath: string) {
  try {
    return (await fs.stat(filePath)).isFile();
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code === "ENOENT") return false;
    throw error;
  }
}

export async function pathIsDirectory(dirPath: string) {
  try {
    return (await fs.stat(dirPath)).isDirectory();
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code === "ENOENT") return false;
    throw error;
  }
}

export async function listDirectoryNames(dirPath: string) {
  try {
    const entries = await fs.readdir(dirPath, { withFileTypes: true });
    return entries.filter((entry) => entry.isDirectory()).map((entry) => entry.name);
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code === "ENOENT") return [];
    throw error;
  }
}

export async function readMetrics(runDir: string) {
  try {
    const text = await fs.readFile(path.join(runDir, "metrics.jsonl"), "utf-8");
    const rows: JsonObject[] = [];
    for (const line of text.split(/\r?\n/)) {
      if (!line.trim()) continue;
      try {
        rows.push(JSON.parse(line) as JsonObject);
      } catch {
        // A row appended while this read was in flight can be torn. Skip it
        // rather than failing the request; the next poll picks it up whole.
      }
    }
    return rows;
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code === "ENOENT") return [];
    throw error;
  }
}

/**
 * The most recent metrics row, parsing only that row.
 *
 * The list view renders live progress for in-flight runs but nothing else from
 * the metrics file, so parsing every line of every run's log on each poll was
 * pure waste.
 */
export async function readLastMetric(runDir: string): Promise<JsonObject | null> {
  try {
    const text = await fs.readFile(path.join(runDir, "metrics.jsonl"), "utf-8");
    const lines = text.split(/\r?\n/);
    for (let index = lines.length - 1; index >= 0; index -= 1) {
      const line = lines[index].trim();
      if (!line) continue;
      try {
        return JSON.parse(line) as JsonObject;
      } catch {
        // The worker appends while the dashboard polls, so the final line can
        // be torn mid-write. Fall back to the last complete row rather than
        // failing the whole request.
        continue;
      }
    }
    return null;
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code === "ENOENT") return null;
    throw error;
  }
}

export async function artifactManifest(runDir: string) {
  const artifacts = [];
  for (const name of RUN_ARTIFACTS) {
    const fullPath = path.join(runDir, ...name.split("/"));
    try {
      const stat = await fs.stat(fullPath);
      if (stat.isFile()) {
        artifacts.push({ name, size: stat.size, updated_at: stat.mtime.toISOString() });
      }
    } catch (error) {
      const code = (error as NodeJS.ErrnoException).code;
      if (code !== "ENOENT" && code !== "ENOTDIR") throw error;
    }
  }
  return artifacts;
}

export function makeId(prefix: string) {
  const stamp = new Date().toISOString().replace(/[-:.TZ]/g, "").slice(0, 14);
  const random = crypto.randomUUID().slice(0, 8);
  return `${prefix}_${stamp}_${random}`;
}
