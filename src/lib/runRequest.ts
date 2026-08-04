import { OVERRIDE_BOUNDS, parseRunOverrides, type RunOverrides } from "./runOverrides.ts";

/**
 * Backends a run can target.
 *
 * `visualization_fixture` is a third value rather than a flavour of
 * `synthetic` so nothing downstream can mistake one for the other: the fixture
 * produces anatomically indexed output with no model behind it, and the
 * synthetic pipeline produces model output with no anatomy behind it.
 */
export const BACKENDS = ["synthetic", "official", "visualization_fixture"] as const;
export type BackendName = (typeof BACKENDS)[number];

export function isBackendName(value: unknown): value is BackendName {
  return typeof value === "string" && (BACKENDS as readonly string[]).includes(value);
}

/** Backends the worker owns. The synthetic path still runs through its own CLI. */
export function isWorkerBackend(backend: BackendName) {
  return backend === "official" || backend === "visualization_fixture";
}

export type ParsedRunRequest =
  | { backend: "synthetic"; overrides: RunOverrides }
  | { backend: "official"; licenseAcknowledged: true }
  | { backend: "visualization_fixture"; timesteps: number };

export type RunRequestResult =
  | { ok: true; value: ParsedRunRequest }
  | { ok: false; code: "invalid_backend" | "invalid_overrides" | "license_required" };

export const FIXTURE_TIMESTEPS = { min: 4, max: 120, default: 40 } as const;

/**
 * Validates a run request as a discriminated union.
 *
 * The point of the union is that each backend accepts a different, disjoint
 * set of fields. Official inference loads a pretrained checkpoint, so exposing
 * epochs or hidden_dim there would be describing a training job that does not
 * exist - those fields are rejected rather than ignored.
 */
export function parseRunRequest(payload: Record<string, unknown>): RunRequestResult {
  const backend = payload.backend === undefined ? "synthetic" : payload.backend;
  if (!isBackendName(backend)) return { ok: false, code: "invalid_backend" };

  if (backend === "synthetic") {
    const overrides = parseRunOverrides(payload.overrides);
    if (!overrides.ok) return { ok: false, code: "invalid_overrides" };
    return { ok: true, value: { backend, overrides: overrides.value } };
  }

  // Training controls belong to no backend but synthetic.
  if (payload.overrides !== undefined) return { ok: false, code: "invalid_overrides" };

  if (backend === "official") {
    if (payload.license_acknowledged !== true) return { ok: false, code: "license_required" };
    return { ok: true, value: { backend, licenseAcknowledged: true } };
  }

  const requested = payload.timesteps;
  let timesteps: number = FIXTURE_TIMESTEPS.default;
  if (requested !== undefined) {
    if (
      typeof requested !== "number" ||
      !Number.isInteger(requested) ||
      requested < FIXTURE_TIMESTEPS.min ||
      requested > FIXTURE_TIMESTEPS.max
    ) {
      return { ok: false, code: "invalid_overrides" };
    }
    timesteps = requested;
  }
  return { ok: true, value: { backend, timesteps } };
}

export { OVERRIDE_BOUNDS };
