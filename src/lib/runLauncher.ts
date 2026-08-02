import { closeSync, openSync } from "node:fs";
import { promises as fs } from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";

import { makeSyntheticConfig } from "./configFactory";
import { createJobWriter } from "./jobState";
import { pathIsFile, ROOT_DIR, safeRunDir, writeJson } from "./localStore";
import type { UploadMetadata } from "./uploads";

export type RunOverrides = {
  hidden_dim?: number;
  output_dim?: number;
  epochs?: number;
};

function pythonPathEnvironment() {
  const current = process.env.PYTHONPATH;
  const sourcePath = path.join(ROOT_DIR, "src");
  return current ? `${sourcePath}${path.delimiter}${current}` : sourcePath;
}

export async function launchSyntheticRun(
  runId: string,
  upload: UploadMetadata,
  overrides: RunOverrides
) {
  const runDir = safeRunDir(runId);
  await fs.mkdir(runDir, { recursive: false });
  const uploadMetadataPath = path.join(ROOT_DIR, "uploads", upload.upload_id, "metadata.json");
  const config = makeSyntheticConfig(runId, uploadMetadataPath, overrides);
  const configPath = path.join(runDir, "launch-config.json");
  const jobPath = path.join(runDir, "job.json");
  await writeJson(configPath, config);

  const writer = createJobWriter(jobPath, {
    run_id: runId,
    status: "pending",
    backend: "synthetic",
    upload_id: upload.upload_id,
    created_at: new Date().toISOString()
  });
  await writer.advance({ status: "pending" });

  const stdout = openSync(path.join(runDir, "stdout.log"), "a");
  const stderr = openSync(path.join(runDir, "stderr.log"), "a");
  const localPython = path.join(
    ROOT_DIR,
    ".venv",
    process.platform === "win32" ? path.join("Scripts", "python.exe") : path.join("bin", "python")
  );
  const python =
    process.env.BRAINENCODER_PYTHON || ((await pathIsFile(localPython)) ? localPython : "python");
  let child;
  try {
    child = spawn(python, ["-m", "brainencoder.cli", "train", "--config", configPath], {
      cwd: ROOT_DIR,
      env: { ...process.env, PYTHONPATH: pythonPathEnvironment() },
      shell: false,
      stdio: ["ignore", stdout, stderr],
      windowsHide: true
    });
  } finally {
    closeSync(stdout);
    closeSync(stderr);
  }

  // Attach both listeners in the same tick as the spawn. A failing spawn emits
  // "error" on process.nextTick, and an unhandled "error" on a ChildProcess
  // throws. Nothing may await between spawn() and these lines.
  child.once("error", () => {
    void writer.settle({
      status: "failed",
      error: {
        code: "run_process_error",
        message: "The run process could not be started."
      },
      completed_at: new Date().toISOString()
    });
  });
  child.once("exit", (code, signal) => {
    void writer.settle({
      status: code === 0 ? "completed" : "failed",
      exit_code: code,
      signal,
      completed_at: new Date().toISOString()
    });
  });
  child.unref();

  await writer.advance({ status: "running", started_at: new Date().toISOString() });
  return { runId, status: writer.snapshot().status };
}
