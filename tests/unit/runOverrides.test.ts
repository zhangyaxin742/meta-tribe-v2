import assert from "node:assert/strict";
import test from "node:test";

import {
  defaultOverrides,
  NUM_HEADS,
  OVERRIDE_BOUNDS,
  parseRunOverrides
} from "../../src/lib/runOverrides.ts";

test("absent overrides fall back to the documented defaults", () => {
  for (const input of [undefined, null, {}]) {
    const result = parseRunOverrides(input);
    assert.ok(result.ok);
    assert.deepEqual(result.value, defaultOverrides());
  }
});

test("every default is inside its own bounds and divides across the heads", () => {
  for (const [field, bounds] of Object.entries(OVERRIDE_BOUNDS)) {
    assert.ok(bounds.default >= bounds.min && bounds.default <= bounds.max, `${field} default`);
  }
  assert.equal(OVERRIDE_BOUNDS.hidden_dim.default % NUM_HEADS, 0);
});

test("out-of-range values are rejected rather than clamped", () => {
  // The original defect: 100000 epochs returned 202 and quietly ran 60.
  const high = parseRunOverrides({ epochs: 100000 });
  assert.ok(!high.ok);
  assert.equal(high.field, "epochs");

  const low = parseRunOverrides({ epochs: 1 });
  assert.ok(!low.ok);
  assert.equal(low.field, "epochs");
});

test("non-integer and non-numeric values are rejected", () => {
  for (const raw of ["18", "drop table", 18.5, NaN, Infinity, null, true, [], {}]) {
    const result = parseRunOverrides({ epochs: raw });
    assert.ok(!result.ok, `${JSON.stringify(raw)} was accepted`);
  }
});

test("unknown keys are rejected without echoing the key back", () => {
  const result = parseRunOverrides({ epochs: 8, __proto__: 1, sneaky: "x" });
  assert.ok(!result.ok);
  assert.equal(result.field, null);
});

test("a non-object payload is rejected", () => {
  for (const input of ["x", 5, true, [1, 2]]) {
    assert.ok(!parseRunOverrides(input).ok, `${JSON.stringify(input)} was accepted`);
  }
});

test("hidden_dim must divide across the attention heads", () => {
  // config.py raises ConfigError on this; previously it surfaced only in stderr.log.
  const result = parseRunOverrides({ hidden_dim: 13 });
  assert.ok(!result.ok);
  assert.equal(result.field, "hidden_dim");

  assert.ok(parseRunOverrides({ hidden_dim: 16 }).ok);
});

test("boundary values are accepted", () => {
  const result = parseRunOverrides({
    hidden_dim: OVERRIDE_BOUNDS.hidden_dim.min,
    output_dim: OVERRIDE_BOUNDS.output_dim.max,
    epochs: OVERRIDE_BOUNDS.epochs.min
  });
  assert.ok(result.ok);
  assert.equal(result.value.hidden_dim, OVERRIDE_BOUNDS.hidden_dim.min);
  assert.equal(result.value.output_dim, OVERRIDE_BOUNDS.output_dim.max);
  assert.equal(result.value.epochs, OVERRIDE_BOUNDS.epochs.min);
});

test("a partial payload keeps defaults for the fields it omits", () => {
  const result = parseRunOverrides({ epochs: 4 });
  assert.ok(result.ok);
  assert.equal(result.value.epochs, 4);
  assert.equal(result.value.hidden_dim, OVERRIDE_BOUNDS.hidden_dim.default);
  assert.equal(result.value.output_dim, OVERRIDE_BOUNDS.output_dim.default);
});
