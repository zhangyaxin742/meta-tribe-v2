import assert from "node:assert/strict";
import test from "node:test";

import {
  BACKENDS,
  FIXTURE_TIMESTEPS,
  isBackendName,
  isWorkerBackend,
  parseRunRequest
} from "../../src/lib/runRequest.ts";

test("an absent backend defaults to synthetic", () => {
  const result = parseRunRequest({ upload_id: "u" });
  assert.ok(result.ok);
  assert.equal(result.value.backend, "synthetic");
});

test("an unknown backend is rejected", () => {
  for (const backend of ["nope", 1, null, "SYNTHETIC"]) {
    const result = parseRunRequest({ backend });
    assert.ok(!result.ok, `${JSON.stringify(backend)} was accepted`);
    assert.equal(result.code, "invalid_backend");
  }
});

test("only worker backends go through the queue", () => {
  assert.ok(isWorkerBackend("official"));
  assert.ok(isWorkerBackend("visualization_fixture"));
  assert.ok(!isWorkerBackend("synthetic"));
});

test("training controls are refused for every backend but synthetic", () => {
  // Loading a pretrained checkpoint is not a configurable training job, so
  // these fields must be rejected rather than quietly ignored.
  for (const backend of ["official", "visualization_fixture"]) {
    const result = parseRunRequest({
      backend,
      license_acknowledged: true,
      overrides: { epochs: 4 }
    });
    assert.ok(!result.ok, `${backend} accepted overrides`);
    assert.equal(result.code, "invalid_overrides");
  }
});

test("official inference requires an explicit licence acknowledgement", () => {
  for (const value of [undefined, false, "yes", 1]) {
    const result = parseRunRequest({ backend: "official", license_acknowledged: value });
    assert.ok(!result.ok, `${JSON.stringify(value)} was accepted`);
    assert.equal(result.code, "license_required");
  }

  const accepted = parseRunRequest({ backend: "official", license_acknowledged: true });
  assert.ok(accepted.ok);
  assert.equal(accepted.value.backend, "official");
});

test("the fixture timestep count is bounded and must be a whole number", () => {
  for (const timesteps of [0, -1, 1000, 4.5, "12", null]) {
    const result = parseRunRequest({ backend: "visualization_fixture", timesteps });
    assert.ok(!result.ok, `${JSON.stringify(timesteps)} was accepted`);
  }

  const defaulted = parseRunRequest({ backend: "visualization_fixture" });
  assert.ok(defaulted.ok);
  assert.equal(
    defaulted.value.backend === "visualization_fixture" && defaulted.value.timesteps,
    FIXTURE_TIMESTEPS.default
  );
});

test("synthetic overrides are still validated through the same rules", () => {
  assert.ok(!parseRunRequest({ backend: "synthetic", overrides: { epochs: 100000 } }).ok);
  assert.ok(parseRunRequest({ backend: "synthetic", overrides: { epochs: 4 } }).ok);
});

test("the backend list and the type guard agree", () => {
  for (const backend of BACKENDS) assert.ok(isBackendName(backend));
  assert.ok(!isBackendName("toString"));
});
