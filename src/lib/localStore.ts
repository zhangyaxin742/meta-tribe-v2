import { promises as fs } from "node:fs";
import path from "node:path";

import { UnsafePathError } from "./apiErrors";

export const ROOT_DIR = path.resolve(/*turbopackIgnore: true*/ process.cwd());
export const UPLOADS_DIR = path.join(/*turbopackIgnore: true*/ ROOT_DIR, "uploads");
export const RUNS_DIR = path.join(/*turbopackIgnore: true*/ ROOT_DIR, "runs");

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

export function safeArtifactPath(runId: string, artifactPath: string[]) {
  const base = safeRunDir(runId);
  const joined = path.resolve(base, ...artifactPath);
  const resolvedBase = path.resolve(base);
  if (joined !== resolvedBase && !joined.startsWith(resolvedBase + path.sep)) {
    throw new UnsafePathError("invalid_artifact_path");
  }
  return joined;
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
  const temporaryPath = `${filePath}.${process.pid}.tmp`;
  await fs.writeFile(temporaryPath, JSON.stringify(payload, null, 2), "utf-8");
  await fs.rename(temporaryPath, filePath);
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
    return text
      .split(/\r?\n/)
      .filter(Boolean)
      .map((line) => JSON.parse(line) as JsonObject);
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code === "ENOENT") return [];
    throw error;
  }
}

export async function artifactManifest(runDir: string) {
  const candidates = [
    "config.resolved.yaml",
    "metrics.jsonl",
    "summary.json",
    "eval_summary.json",
    path.join("checkpoints", "final.pt"),
    path.join("predictions", "synthetic_eval.npz")
  ];
  const artifacts = [];
  for (const relPath of candidates) {
    const fullPath = path.join(runDir, relPath);
    try {
      const stat = await fs.stat(fullPath);
      if (stat.isFile()) {
        artifacts.push({
          name: relPath.replaceAll("\\", "/"),
          size: stat.size,
          updated_at: stat.mtime.toISOString()
        });
      }
    } catch (error) {
      const code = (error as NodeJS.ErrnoException).code;
      if (code !== "ENOENT") throw error;
    }
  }
  return artifacts;
}

export function makeId(prefix: string) {
  const stamp = new Date().toISOString().replace(/[-:.TZ]/g, "").slice(0, 14);
  const random = crypto.randomUUID().slice(0, 8);
  return `${prefix}_${stamp}_${random}`;
}
