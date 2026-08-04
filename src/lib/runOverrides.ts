/**
 * Bounds for the synthetic run's tunable dimensions.
 *
 * No node: imports here, so the dashboard can render its inputs from the same
 * source the API validates against.
 */
export const OVERRIDE_BOUNDS = {
  hidden_dim: { min: 12, max: 192, step: 4, default: 48 },
  output_dim: { min: 8, max: 512, step: 8, default: 64 },
  epochs: { min: 2, max: 60, step: 1, default: 18 }
} as const;

export type OverrideField = keyof typeof OVERRIDE_BOUNDS;

export type RunOverrides = { [K in OverrideField]: number };

export type ParseResult =
  | { ok: true; value: RunOverrides }
  | { ok: false; field: OverrideField | null };

const FIELDS = Object.keys(OVERRIDE_BOUNDS) as OverrideField[];

/** The synthetic model splits hidden_dim across this many attention heads. */
export const NUM_HEADS = 4;

export function defaultOverrides(): RunOverrides {
  return {
    hidden_dim: OVERRIDE_BOUNDS.hidden_dim.default,
    output_dim: OVERRIDE_BOUNDS.output_dim.default,
    epochs: OVERRIDE_BOUNDS.epochs.default
  };
}

/**
 * Validates run overrides. Every rule rejects rather than coercing: silently
 * clamping meant a request for 100000 epochs returned 202 and quietly ran 60,
 * and a non-numeric value ran the default instead of reporting the mistake.
 */
export function parseRunOverrides(input: unknown): ParseResult {
  if (input === undefined || input === null) {
    return { ok: true, value: defaultOverrides() };
  }
  if (typeof input !== "object" || Array.isArray(input)) {
    return { ok: false, field: null };
  }

  const record = input as Record<string, unknown>;
  for (const key of Object.keys(record)) {
    // Do not echo an attacker-chosen key back in the response.
    if (!FIELDS.includes(key as OverrideField)) return { ok: false, field: null };
  }

  const value = defaultOverrides();
  for (const field of FIELDS) {
    const raw = record[field];
    if (raw === undefined) continue;

    const bounds = OVERRIDE_BOUNDS[field];
    if (typeof raw !== "number" || !Number.isInteger(raw)) return { ok: false, field };
    if (raw < bounds.min || raw > bounds.max) return { ok: false, field };
    value[field] = raw;
  }

  // config.py rejects a hidden_dim that does not divide across the heads, and
  // that failure would otherwise surface only in stderr.log.
  if (value.hidden_dim % NUM_HEADS !== 0) return { ok: false, field: "hidden_dim" };

  return { ok: true, value };
}
