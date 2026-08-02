import assert from "node:assert/strict";
import path from "node:path";
import test from "node:test";

import { UnsafePathError } from "../../src/lib/apiErrors.ts";
import { RUN_ARTIFACTS, resolveArtifactName, safeArtifactPath } from "../../src/lib/localStore.ts";

test("every allowlisted artifact resolves to itself", () => {
  for (const name of RUN_ARTIFACTS) {
    assert.equal(resolveArtifactName(name.split("/")), name);
  }
});

test("well-formed names outside the allowlist return null, not a path", () => {
  // These exist on disk and previously leaked host paths and tracebacks.
  for (const name of ["launch-config.json", "job.json", "stdout.log", "stderr.log"]) {
    assert.equal(resolveArtifactName([name]), null, `${name} is still reachable`);
    assert.equal(safeArtifactPath("run_x", [name]), null);
  }
});

test("traversal is rejected before any path join, on either separator", () => {
  const attempts = [
    [".."],
    ["..", "..", "package.json"],
    ["..\\..\\package.json"],
    ["../../package.json"],
    ["."],
    [""],
    ["summary.json", ".."],
    ["C:", "Windows", "system32"],
    ["sum\0mary.json"]
  ];
  for (const attempt of attempts) {
    assert.throws(
      () => resolveArtifactName(attempt),
      UnsafePathError,
      `${JSON.stringify(attempt)} was not rejected`
    );
  }
});

test("an empty artifact path is rejected", () => {
  assert.throws(() => resolveArtifactName([]), UnsafePathError);
});

test("a resolved artifact stays inside its run directory", () => {
  const resolved = safeArtifactPath("run_x", ["checkpoints", "final.pt"]);
  assert.ok(resolved);
  assert.ok(resolved.endsWith(path.join("run_x", "checkpoints", "final.pt")));
});

test("an unsafe run id is rejected before the artifact name is considered", () => {
  assert.throws(() => safeArtifactPath("../etc", ["summary.json"]), UnsafePathError);
});
