import { closeSync, openSync } from "node:fs";
import { promises as fs } from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";

import { makeSyntheticConfig } from "./configFactory";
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
  await writeJson(jobPath, {
    run_id: runId,
    status: "pending",
    upload_id: upload.upload_id,
    created_at: new Date().toISOString()
  });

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

  await writeJson(jobPath, {
    run_id: runId,
    status: "running",
    upload_id: upload.upload_id,
    pid: child.pid,
    created_at: new Date().toISOString(),
    started_at: new Date().toISOString()
  });

  child.once("error", (error) => {
    void writeJson(jobPath, {
      run_id: runId,
      status: "failed",
      upload_id: upload.upload_id,
      error: { type: error.name, message: error.message },
      completed_at: new Date().toISOString()
    });
  });
  child.once("exit", (code, signal) => {
    void writeJson(jobPath, {
      run_id: runId,
      status: code === 0 ? "completed" : "failed",
      upload_id: upload.upload_id,
      exit_code: code,
      signal,
      completed_at: new Date().toISOString()
    });
  });
  child.unref();
  return { runId, status: "running" as const };
}
