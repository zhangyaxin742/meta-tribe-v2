import { closeSync, openSync } from "node:fs";
import { promises as fs } from "node:fs";
import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";

import { createJobWriter } from "./jobState.ts";
import { ROOT_DIR, safeRunDir, safeUploadDir, writeJson } from "./localStore.ts";
import { resolvePython } from "./pythonRuntime.ts";
import type { ParsedRunRequest } from "./runRequest.ts";
import { logServerError } from "./serverLog.ts";
import type { UploadMetadata } from "./uploads.ts";

export const QUEUE_DIR = path.join(ROOT_DIR, "queue");

async function sha256File(filePath: string) {
  const digest = createHash("sha256");
  for await (const chunk of createReadStream(filePath)) digest.update(chunk as Buffer);
  return digest.digest("hex");
}

function optionsFor(request: ParsedRunRequest) {
  if (request.backend === "official") return { license_acknowledged: true };
  if (request.backend === "visualization_fixture") return { timesteps: request.timesteps };
  return {};
}

/**
 * Creates a worker-owned run.
 *
 * Next.js writes the request and enqueues it, then starts a worker to drain
 * the queue. It never runs inference in the request itself.
 */
export async function launchWorkerRun(
  runId: string,
  upload: UploadMetadata,
  request: ParsedRunRequest
) {
  const runDir = safeRunDir(runId);
  await fs.mkdir(runDir, { recursive: false });
  await fs.mkdir(QUEUE_DIR, { recursive: true });

  const sourcePath = path.join(safeUploadDir(upload.upload_id), upload.source_path);
  const inferenceRequest = {
    schema: "tribe_inference.request/1",
    request_id: `req_${runId}`,
    run_id: runId,
    backend: request.backend,
    created_at: new Date().toISOString(),
    options: optionsFor(request),
    stimulus: {
      path: sourcePath,
      sha256: await sha256File(sourcePath),
      media_type: upload.media_type,
      size_bytes: upload.size_bytes,
      duration_seconds: null
    }
  };
  await writeJson(path.join(runDir, "request.json"), inferenceRequest);

  const writer = createJobWriter(
    path.join(runDir, "job.json"),
    {
      run_id: runId,
      status: "pending",
      backend: request.backend,
      upload_id: upload.upload_id,
      created_at: new Date().toISOString()
    },
    (error) => logServerError("job-write", error)
  );
  await writer.advance({ status: "pending" });

  const python = await resolvePython();
  setImmediate(() => {
    void startWorker(runId, runDir, python, inferenceRequest, writer);
  });

  return { runId, status: "pending" as const };
}

async function startWorker(
  runId: string,
  runDir: string,
  python: string,
  inferenceRequest: Record<string, unknown>,
  writer: ReturnType<typeof createJobWriter>
) {
  try {
    // Enqueue from the worker process itself so the queue's claim protocol
    // owns the entry's whole lifetime.
    const enqueueScript = path.join(ROOT_DIR, "scripts", "enqueue_run.py");

    const stdout = openSync(path.join(runDir, "stdout.log"), "a");
    const stderr = openSync(path.join(runDir, "stderr.log"), "a");
    let child;
    try {
      child = spawn(
        python,
        [enqueueScript, "--queue", QUEUE_DIR, "--runs", path.dirname(runDir), "--run-id", runId],
        {
          cwd: ROOT_DIR,
          env: {
            ...process.env,
            PYTHONPATH: [path.join(ROOT_DIR, "src"), process.env.PYTHONPATH]
              .filter(Boolean)
              .join(path.delimiter)
          },
          shell: false,
          stdio: ["ignore", stdout, stderr],
          windowsHide: true
        }
      );
    } finally {
      closeSync(stdout);
      closeSync(stderr);
    }

    child.once("error", (error) => {
      logServerError(`worker:${runId}`, error);
      void writer.settle({
        status: "failed",
        error: { code: "run_process_error", message: "The run process could not be started." },
        completed_at: new Date().toISOString()
      });
    });
    child.once("exit", (code, signal) => {
      const failed = code !== 0;
      void writer.settle({
        status: failed ? "failed" : "completed",
        exit_code: code,
        signal,
        ...(failed
          ? {
              error: {
                code: "run_exited_nonzero",
                message: "The run process exited before completing."
              }
            }
          : {}),
        completed_at: new Date().toISOString()
      });
    });
    child.unref();

    await writer.advance({ status: "running", started_at: new Date().toISOString() });
  } catch (error) {
    logServerError(`worker:${runId}`, error);
    void writer.settle({
      status: "failed",
      error: { code: "run_process_error", message: "The run process could not be started." },
      completed_at: new Date().toISOString()
    });
  }
}
