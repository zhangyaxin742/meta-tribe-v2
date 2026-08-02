import { promises as fs } from "node:fs";
import { randomUUID } from "node:crypto";

export type JobStatus = "pending" | "running" | "completed" | "failed";

export type JobError = {
  code: string;
  message: string;
};

export type JobRecord = {
  run_id: string;
  status: JobStatus;
  backend: string;
  upload_id: string;
  created_at: string;
  started_at?: string;
  completed_at?: string;
  exit_code?: number | null;
  signal?: string | null;
  error?: JobError;
};

export type JobPatch = Partial<Omit<JobRecord, "run_id" | "backend" | "upload_id" | "created_at">>;

export type TerminalPatch = JobPatch & { status: "completed" | "failed" };

export type JobWriter = {
  advance(patch: JobPatch): Promise<void>;
  settle(patch: TerminalPatch): Promise<void>;
  snapshot(): JobRecord;
  flush(): Promise<void>;
};

async function writeJobRecord(jobPath: string, record: JobRecord) {
  const temporaryPath = `${jobPath}.${process.pid}.${randomUUID()}.tmp`;
  try {
    await fs.writeFile(temporaryPath, `${JSON.stringify(record, null, 2)}\n`, "utf-8");
    await fs.rename(temporaryPath, jobPath);
  } catch (error) {
    await fs.rm(temporaryPath, { force: true }).catch(() => {});
    throw error;
  }
}

/**
 * Serializes job.json writes so the file converges on the last state the
 * caller asked for, not the last write that happened to finish.
 *
 * A child process can emit "error" or "exit" while an earlier status write is
 * still in flight. Without ordering, that earlier write lands last and strands
 * the run at "running" forever.
 */
export function createJobWriter(
  jobPath: string,
  base: JobRecord,
  onError?: (error: unknown) => void
): JobWriter {
  let record: JobRecord = { ...base };
  let settled = false;
  let chain: Promise<void> = Promise.resolve();

  function enqueue(patch: JobPatch) {
    // Merge synchronously so call order decides the final state.
    record = { ...record, ...patch };
    const pending = { ...record };
    chain = chain.then(async () => {
      try {
        await writeJobRecord(jobPath, pending);
      } catch (error) {
        onError?.(error);
      }
    });
    return chain;
  }

  return {
    advance(patch) {
      if (settled) return chain;
      return enqueue(patch);
    },
    settle(patch) {
      if (settled) return chain;
      settled = true;
      return enqueue(patch);
    },
    snapshot() {
      return { ...record };
    },
    flush() {
      return chain;
    }
  };
}
