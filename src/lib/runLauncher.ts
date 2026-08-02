import { closeSync, openSync } from "node:fs";
import { promises as fs } from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";

import { API_ERRORS } from "./apiErrors.ts";
import { makeSyntheticConfig } from "./configFactory.ts";
import { createJobWriter, type JobWriter } from "./jobState.ts";
import {
  launchArgv,
  resolveLaunchProfile,
  resolveSpawnDelayMs,
  type LaunchProfileName
} from "./launchProfiles.ts";
import { pathIsFile, ROOT_DIR, safeRunDir, writeJson } from "./localStore.ts";
import type { RunOverrides } from "./runOverrides.ts";
import { logServerError } from "./serverLog.ts";
import type { UploadMetadata } from "./uploads.ts";

function pythonPathEnvironment() {
  const current = process.env.PYTHONPATH;
  const sourcePath = path.join(ROOT_DIR, "src");
  return current ? `${sourcePath}${path.delimiter}${current}` : sourcePath;
}

async function resolvePython() {
  const override = process.env.BRAINENCODER_PYTHON;
  if (override) {
    // Fail loudly rather than spawning whatever the name resolves to on PATH.
    if (!(await pathIsFile(override))) {
      throw new Error("BRAINENCODER_PYTHON does not point at an existing file.");
    }
    return override;
  }
  const localPython = path.join(
    ROOT_DIR,
    ".venv",
    process.platform === "win32" ? path.join("Scripts", "python.exe") : path.join("bin", "python")
  );
  return (await pathIsFile(localPython)) ? localPython : "python";
}

function startChild(
  writer: JobWriter,
  profile: LaunchProfileName,
  python: string,
  argv: string[],
  runDir: string
) {
  const stdout = openSync(path.join(runDir, "stdout.log"), "a");
  const stderr = openSync(path.join(runDir, "stderr.log"), "a");
  let child;
  try {
    child = spawn(python, argv, {
      cwd: ROOT_DIR,
      env: { ...process.env, PYTHONPATH: pythonPathEnvironment() },
      shell: false,
      stdio: ["ignore", stdout, stderr],
      windowsHide: true
    });
  } catch (error) {
    logServerError(`launch:${profile}`, error);
    void writer.settle({
      status: "failed",
      error: { code: "run_process_error", message: "The run process could not be started." },
      completed_at: new Date().toISOString()
    });
    return;
  } finally {
    closeSync(stdout);
    closeSync(stderr);
  }

  // Attach both listeners in the same tick as the spawn. A failing spawn emits
  // "error" on process.nextTick, and an unhandled "error" on a ChildProcess
  // throws. Nothing may await between spawn() and these lines.
  child.once("error", (error) => {
    logServerError(`launch:${profile}`, error);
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
      // Without this a nonzero exit produced a failed run with no stated
      // reason at all. The detail stays in stderr.log, which is not served.
      ...(failed
        ? {
            error: {
              code: "run_exited_nonzero",
              message: API_ERRORS.run_exited_nonzero.message
            }
          }
        : {}),
      completed_at: new Date().toISOString()
    });
  });
  child.unref();

  void writer.advance({ status: "running", started_at: new Date().toISOString() });
}

export async function launchSyntheticRun(
  runId: string,
  upload: UploadMetadata,
  overrides: RunOverrides
) {
  const profile = resolveLaunchProfile();
  const runDir = safeRunDir(runId);
  await fs.mkdir(runDir, { recursive: false });

  const uploadMetadataPath = path.join(ROOT_DIR, "uploads", upload.upload_id, "metadata.json");
  const configPath = path.join(runDir, "launch-config.json");
  const jobPath = path.join(runDir, "job.json");
  await writeJson(configPath, makeSyntheticConfig(runId, uploadMetadataPath, overrides));

  const writer = createJobWriter(
    jobPath,
    {
      run_id: runId,
      status: "pending",
      backend: "synthetic",
      upload_id: upload.upload_id,
      created_at: new Date().toISOString()
    },
    (error) => logServerError("job-write", error)
  );
  await writer.advance({ status: "pending" });

  const python = await resolvePython();
  const argv = launchArgv(profile, configPath, runDir);
  const delayMs = resolveSpawnDelayMs(profile);

  // The request returns while the run is still pending. Spawning inside the
  // request made "pending" exist only between two writes, so it could never be
  // observed, and the 202 claimed "running" for a child that might already
  // have failed to start.
  const begin = () => startChild(writer, profile, python, argv, runDir);
  if (delayMs > 0) {
    setTimeout(begin, delayMs).unref();
  } else {
    setImmediate(begin);
  }

  return { runId, status: "pending" as const };
}
