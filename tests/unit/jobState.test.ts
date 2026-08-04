import assert from "node:assert/strict";
import { promises as fs } from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import { createJobWriter, type JobRecord } from "../../src/lib/jobState.ts";

async function withJobPath(run: (jobPath: string) => Promise<void>) {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), "jobstate-"));
  try {
    await run(path.join(dir, "job.json"));
  } finally {
    await fs.rm(dir, { recursive: true, force: true });
  }
}

function baseRecord(): JobRecord {
  return {
    run_id: "run_test",
    status: "pending",
    backend: "synthetic",
    upload_id: "upload_test",
    created_at: "2026-08-02T00:00:00.000Z"
  };
}

async function readJob(jobPath: string) {
  return JSON.parse(await fs.readFile(jobPath, "utf-8")) as JobRecord;
}

test("a failure settled before the running write still wins", async () => {
  await withJobPath(async (jobPath) => {
    const writer = createJobWriter(jobPath, baseRecord());

    // Reproduces the original defect: the child fails while the "running"
    // write is still in flight. The failure must survive.
    const running = writer.advance({ status: "running", started_at: "t1" });
    await writer.settle({
      status: "failed",
      error: { code: "run_process_error", message: "The run process could not be started." }
    });
    await running;
    await writer.flush();

    const job = await readJob(jobPath);
    assert.equal(job.status, "failed");
    assert.equal(job.error?.code, "run_process_error");
  });
});

test("advances after a settle are dropped", async () => {
  await withJobPath(async (jobPath) => {
    const writer = createJobWriter(jobPath, baseRecord());
    await writer.settle({ status: "completed", exit_code: 0 });
    await writer.advance({ status: "running" });
    await writer.flush();

    const job = await readJob(jobPath);
    assert.equal(job.status, "completed");
    assert.equal(job.exit_code, 0);
  });
});

test("only the first settle is honoured", async () => {
  await withJobPath(async (jobPath) => {
    const writer = createJobWriter(jobPath, baseRecord());
    await writer.settle({ status: "failed", exit_code: 3 });
    await writer.settle({ status: "completed", exit_code: 0 });
    await writer.flush();

    assert.equal((await readJob(jobPath)).status, "failed");
  });
});

test("concurrent advances resolve in call order, not completion order", async () => {
  await withJobPath(async (jobPath) => {
    const writer = createJobWriter(jobPath, baseRecord());
    void writer.advance({ status: "pending" });
    void writer.advance({ status: "running", started_at: "t1" });
    await writer.flush();

    const job = await readJob(jobPath);
    assert.equal(job.status, "running");
    assert.equal(job.started_at, "t1");
  });
});

test("patches merge onto the base record rather than replacing it", async () => {
  await withJobPath(async (jobPath) => {
    const writer = createJobWriter(jobPath, baseRecord());
    await writer.advance({ status: "running", started_at: "t1" });
    await writer.settle({ status: "completed", exit_code: 0, completed_at: "t2" });
    await writer.flush();

    const job = await readJob(jobPath);
    assert.equal(job.run_id, "run_test");
    assert.equal(job.upload_id, "upload_test");
    assert.equal(job.backend, "synthetic");
    assert.equal(job.created_at, "2026-08-02T00:00:00.000Z");
    assert.equal(job.started_at, "t1");
    assert.equal(job.completed_at, "t2");
  });
});

test("a write failure is reported without wedging the chain", async () => {
  await withJobPath(async (jobPath) => {
    const errors: unknown[] = [];
    const unwritable = path.join(jobPath, "nested", "job.json");
    const writer = createJobWriter(unwritable, baseRecord(), (error) => errors.push(error));

    await writer.advance({ status: "running" });
    await writer.settle({ status: "completed" });
    await writer.flush();

    assert.equal(errors.length, 2);
    assert.equal(writer.snapshot().status, "completed");
  });
});
