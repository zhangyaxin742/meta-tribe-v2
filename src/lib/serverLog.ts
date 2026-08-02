import os from "node:os";

const SENSITIVE_KEY = /(TOKEN|SECRET|KEY|PASSWORD|CREDENTIAL)/i;
const MAX_DETAIL_LENGTH = 2000;

function replacements() {
  // process.cwd() is already absolute; wrapping it in path.resolve added
  // nothing and left the build tracer unable to scope this module.
  const pairs: Array<[string, string]> = [
    [process.cwd(), "<root>"],
    [os.homedir(), "<home>"],
    [os.tmpdir(), "<tmp>"]
  ];
  for (const [key, value] of Object.entries(process.env)) {
    if (value && value.length >= 8 && SENSITIVE_KEY.test(key)) {
      pairs.push([value, `<${key.toLowerCase()}>`]);
    }
  }
  // Longest first, so a nested path is not partially rewritten by its parent.
  return pairs.filter(([from]) => from).sort((a, b) => b[0].length - a[0].length);
}

/**
 * Strips host paths and secret-valued environment variables out of text
 * before it reaches a log. Server logs are the only place internal failure
 * detail is allowed to surface, and they still must not carry credentials.
 */
export function redact(text: string) {
  let output = text;
  for (const [from, to] of replacements()) {
    output = output.split(from).join(to);
    // Windows paths reach us in both separator styles.
    const alternate = from.includes("\\") ? from.replaceAll("\\", "/") : from.replaceAll("/", "\\");
    if (alternate !== from) output = output.split(alternate).join(to);
  }
  return output.length > MAX_DETAIL_LENGTH ? `${output.slice(0, MAX_DETAIL_LENGTH)}...` : output;
}

export function describeError(error: unknown) {
  if (error instanceof Error) {
    const errno = (error as NodeJS.ErrnoException).code;
    return redact(`${error.name}${errno ? `(${errno})` : ""}: ${error.message}`);
  }
  return redact(String(error));
}

export function logServerError(context: string, error: unknown) {
  console.error(`[${context}] ${describeError(error)}`);
}
