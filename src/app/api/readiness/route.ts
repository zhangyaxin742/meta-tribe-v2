import { spawn } from "node:child_process";
import path from "node:path";

import { apiError, internalError } from "@/lib/apiResponse";
import { ROOT_DIR } from "@/lib/localStore";
import { pythonPathEnvironment, resolvePython } from "@/lib/pythonRuntime";
import { isBackendName } from "@/lib/runRequest";
import { NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const CACHE_MS = 10_000;
const TIMEOUT_MS = 20_000;

const cache = new Map<string, { at: number; payload: unknown }>();

function runReadiness(python: string, backend: string): Promise<unknown> {
  return new Promise((resolve, reject) => {
    const child = spawn(python, ["-m", "tribe_inference", "readiness", "--backend", backend, "--json"], {
      cwd: ROOT_DIR,
      env: { ...process.env, PYTHONPATH: pythonPathEnvironment() },
      shell: false,
      windowsHide: true
    });

    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (chunk) => (stdout += chunk));
    child.stderr.on("data", (chunk) => (stderr += chunk));

    const timer = setTimeout(() => {
      child.kill();
      reject(new Error("readiness timed out"));
    }, TIMEOUT_MS);

    child.once("error", (error) => {
      clearTimeout(timer);
      reject(error);
    });
    child.once("close", () => {
      clearTimeout(timer);
      try {
        // Exit code is non-zero when a backend is not ready, which is a valid
        // answer rather than a failure.
        resolve(JSON.parse(stdout));
      } catch {
        reject(new Error(stderr || "readiness produced no JSON"));
      }
    });
  });
}

export async function GET(request: Request) {
  try {
    const backend = new URL(request.url).searchParams.get("backend") ?? "official";
    if (!isBackendName(backend)) return apiError("invalid_backend");

    const cached = cache.get(backend);
    if (cached && Date.now() - cached.at < CACHE_MS) {
      return NextResponse.json(cached.payload);
    }

    const payload = await runReadiness(await resolvePython(), backend);
    cache.set(backend, { at: Date.now(), payload });
    return NextResponse.json(payload);
  } catch (error) {
    return internalError("readiness_failed", error, "GET /api/readiness");
  }
}
