import { NextResponse } from "next/server";

import { API_ERRORS, errorCodeOf, type ApiErrorCode } from "./apiErrors.ts";
import { logServerError } from "./serverLog.ts";

/** Builds a structured error response from the allowlist. */
export function apiError(code: ApiErrorCode) {
  const { status, message } = API_ERRORS[code];
  return NextResponse.json({ error: { code, message } }, { status });
}

/**
 * Handles an unexpected failure: the client gets the allowlisted message for
 * `fallback`, and the sanitized detail goes to the server log only.
 *
 * If the error carries its own allowlisted code (an unsafe path, an
 * unsupported upload) that code is returned instead, since it is expected.
 */
export function internalError(fallback: ApiErrorCode, error: unknown, context: string) {
  const known = errorCodeOf(error);
  if (known) return apiError(known);
  logServerError(context, error);
  return apiError(fallback);
}
