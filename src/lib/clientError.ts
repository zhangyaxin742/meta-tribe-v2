/**
 * Reads the message out of a structured {error:{code,message}} payload.
 *
 * Lives apart from apiResponse so client components do not pull in
 * next/server through the import graph.
 */
export function errorMessage(payload: unknown, fallback: string) {
  if (!payload || typeof payload !== "object") return fallback;
  const error = (payload as { error?: unknown }).error;
  if (typeof error === "string") return error;
  if (error && typeof error === "object") {
    const message = (error as { message?: unknown }).message;
    if (typeof message === "string") return message;
  }
  return fallback;
}
