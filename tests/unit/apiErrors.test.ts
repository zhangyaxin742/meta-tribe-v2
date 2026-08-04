import assert from "node:assert/strict";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import {
  API_ERRORS,
  errorCodeOf,
  isApiErrorCode,
  UnsafePathError,
  UnsupportedUploadError
} from "../../src/lib/apiErrors.ts";
import { describeError, redact } from "../../src/lib/serverLog.ts";

test("every allowlisted error has a sane status and a non-empty message", () => {
  for (const [code, entry] of Object.entries(API_ERRORS)) {
    assert.ok(entry.status >= 400 && entry.status < 600, `${code} has status ${entry.status}`);
    assert.ok(entry.message.length > 0, `${code} has an empty message`);
  }
});

test("no allowlisted message leaks a path, a drive letter, or an interpreter name", () => {
  for (const [code, entry] of Object.entries(API_ERRORS)) {
    assert.doesNotMatch(entry.message, /[/\\]|[A-Za-z]:|python|node_modules/i, `${code} leaks detail`);
  }
});

test("typed errors carry an allowlisted code", () => {
  assert.equal(errorCodeOf(new UnsafePathError("invalid_run_id")), "invalid_run_id");
  assert.equal(errorCodeOf(new UnsupportedUploadError()), "unsupported_file_type");
  assert.equal(errorCodeOf(new Error("spawn python ENOENT")), null);
  assert.equal(errorCodeOf("not an error"), null);
});

test("isApiErrorCode rejects unknown and inherited keys", () => {
  assert.ok(isApiErrorCode("run_not_found"));
  assert.ok(!isApiErrorCode("toString"));
  assert.ok(!isApiErrorCode("constructor"));
  assert.ok(!isApiErrorCode("nope"));
});

test("redact removes the repository root, the home directory, and both separator styles", () => {
  const root = path.resolve(process.cwd());
  const text = `failed at ${root}${path.sep}runs${path.sep}x and ${root.replaceAll("\\", "/")}/y`;
  const output = redact(text);

  assert.ok(!output.includes(root), "root path survived redaction");
  assert.ok(!output.includes(root.replaceAll("\\", "/")), "posix-style root survived redaction");
  assert.ok(output.includes("<root>"));

  assert.ok(!redact(`in ${os.homedir()}`).includes(os.homedir()));
});

test("describeError keeps the errno but drops the host path", () => {
  const error = Object.assign(
    new Error(`ENOENT: no such file, open '${path.join(process.cwd(), "runs", "x.json")}'`),
    { code: "ENOENT" }
  );
  const described = describeError(error);

  assert.match(described, /ENOENT/);
  assert.ok(!described.includes(process.cwd()));
  assert.ok(described.includes("<root>"));
});

test("redact truncates very long detail", () => {
  assert.ok(redact("x".repeat(5000)).length <= 2003);
});
