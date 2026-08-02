import path from "node:path";

import { pathIsFile, ROOT_DIR } from "./localStore.ts";

/**
 * Resolves the interpreter to spawn.
 *
 * An explicit override must exist: otherwise a typo silently falls through to
 * whatever "python" resolves to on PATH.
 */
export async function resolvePython() {
  const override = process.env.BRAINENCODER_PYTHON;
  if (override) {
    if (!(await pathIsFile(override))) {
      throw new Error("BRAINENCODER_PYTHON does not point at an existing file.");
    }
    return override;
  }
  const localPython = path.join(
    ROOT_DIR,
    ".venv",
    process.platform === "win32" ? path.join("Scripts", "python.exe") : path.join("bin", "python")
  );
  return (await pathIsFile(localPython)) ? localPython : "python";
}

export function pythonPathEnvironment() {
  const current = process.env.PYTHONPATH;
  const sourcePath = path.join(ROOT_DIR, "src");
  return current ? `${sourcePath}${path.delimiter}${current}` : sourcePath;
}
