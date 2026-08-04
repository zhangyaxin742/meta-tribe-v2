import { expect, test } from "@playwright/test";

import { TEXT_FIXTURE } from "./helpers";

/**
 * Pure API assertions. Runs with BRAINENCODER_MAX_UPLOAD_BYTES lowered so the
 * 413 path costs kilobytes rather than 100 MB. See scripts/run-e2e.mjs.
 */
const UPLOAD_LIMIT_BYTES = 4096;

test("rejects an unsupported file type", async ({ request }) => {
  const response = await request.post("/api/uploads", {
    multipart: {
      file: {
        name: "fixture.exe",
        mimeType: "application/octet-stream",
        buffer: Buffer.from("not executable", "utf-8")
      }
    }
  });
  expect(response.status()).toBe(415);
  await expect(response.json()).resolves.toMatchObject({
    error: { code: "unsupported_file_type" }
  });
});

test("rejects an upload larger than the ceiling", async ({ request }) => {
  const response = await request.post("/api/uploads", {
    multipart: {
      file: {
        name: "large.txt",
        mimeType: "text/plain",
        buffer: Buffer.alloc(UPLOAD_LIMIT_BYTES * 2, "x")
      }
    }
  });
  expect(response.status()).toBe(413);
  await expect(response.json()).resolves.toMatchObject({ error: { code: "file_too_large" } });
});

test("rejects an empty upload and a missing file field", async ({ request }) => {
  const empty = await request.post("/api/uploads", {
    multipart: {
      file: { name: "empty.txt", mimeType: "text/plain", buffer: Buffer.alloc(0) }
    }
  });
  expect(empty.status()).toBe(400);
  await expect(empty.json()).resolves.toMatchObject({ error: { code: "file_empty" } });

  const missing = await request.post("/api/uploads", { multipart: { note: "no file here" } });
  expect(missing.status()).toBe(400);
  await expect(missing.json()).resolves.toMatchObject({ error: { code: "file_required" } });
});

test("rejects a malformed run request body", async ({ request }) => {
  // A Buffer is sent verbatim; a string would be re-encoded as a JSON string
  // and would therefore parse successfully.
  const badJson = await request.post("/api/runs", {
    headers: { "content-type": "application/json" },
    data: Buffer.from("{not json", "utf-8")
  });
  expect(badJson.status()).toBe(400);
  await expect(badJson.json()).resolves.toMatchObject({ error: { code: "invalid_json" } });

  const noUpload = await request.post("/api/runs", { data: {} });
  expect(noUpload.status()).toBe(400);
  await expect(noUpload.json()).resolves.toMatchObject({ error: { code: "upload_id_required" } });
});

test("rejects out-of-range and non-integer overrides rather than clamping", async ({ request }) => {
  const upload = await request.post("/api/uploads", { multipart: { file: TEXT_FIXTURE } });
  expect(upload.status()).toBe(201);
  const uploadId = (await upload.json()).upload.upload_id as string;

  for (const overrides of [
    { epochs: 100000 },
    { epochs: "18" },
    { epochs: 2.5 },
    { hidden_dim: 13 },
    { unknown_field: 1 }
  ]) {
    const response = await request.post("/api/runs", { data: { upload_id: uploadId, overrides } });
    expect(response.status(), `overrides=${JSON.stringify(overrides)}`).toBe(400);
    await expect(response.json()).resolves.toMatchObject({ error: { code: "invalid_overrides" } });
  }
});

test("returns 404 for a missing run and a missing upload", async ({ request }) => {
  const run = await request.get("/api/runs/run_missing");
  expect(run.status()).toBe(404);
  await expect(run.json()).resolves.toMatchObject({ error: { code: "run_not_found" } });

  const start = await request.post("/api/runs", { data: { upload_id: "upload_missing" } });
  expect(start.status()).toBe(404);
  await expect(start.json()).resolves.toMatchObject({ error: { code: "upload_not_found" } });
});

test("rejects traversal and refuses unlisted run files", async ({ request }) => {
  const upload = await request.post("/api/uploads", { multipart: { file: TEXT_FIXTURE } });
  const uploadId = (await upload.json()).upload.upload_id as string;
  const started = await request.post("/api/runs", { data: { upload_id: uploadId } });
  expect(started.status()).toBe(202);
  const runId = (await started.json()).run_id as string;

  // Both separator styles, so the assertion holds on Windows and on Linux CI.
  for (const probe of ["..%5C..%5Cpackage.json", "..%2F..%2Fpackage.json", "%2e%2e%2Fpackage.json"]) {
    const response = await request.get(`/api/runs/${runId}/artifacts/${probe}`);
    expect(response.status(), `probe=${probe}`).toBe(400);
    await expect(response.json()).resolves.toMatchObject({
      error: { code: "invalid_artifact_path" }
    });
  }

  // These exist on disk and leak host paths and tracebacks, so they must not
  // be reachable even though the run directory contains them.
  for (const name of ["launch-config.json", "job.json", "stdout.log", "stderr.log"]) {
    const response = await request.get(`/api/runs/${runId}/artifacts/${name}`);
    expect(response.status(), `name=${name}`).toBe(404);
    await expect(response.json()).resolves.toMatchObject({ error: { code: "artifact_not_found" } });
  }
});

test("an invalid run id is rejected before any filesystem access", async ({ request }) => {
  const response = await request.get("/api/runs/..%2F..%2Fetc");
  expect([400, 404]).toContain(response.status());
  const payload = await response.json();
  expect(["invalid_run_id", "run_not_found"]).toContain(payload.error.code);
});

test("no error response leaks a host path or the interpreter", async ({ request }) => {
  const responses = await Promise.all([
    request.get("/api/runs/run_missing"),
    request.post("/api/runs", { data: {} }),
    request.post("/api/runs", { data: { upload_id: "upload_missing" } })
  ]);
  for (const response of responses) {
    const body = await response.text();
    expect(body).not.toMatch(/[A-Za-z]:\\|\/Users\/|\/home\/|python|node_modules|Traceback/i);
  }
});
