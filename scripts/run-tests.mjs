import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));

const venvPython = path.join(
  root,
  ".venv",
  process.platform === "win32" ? path.join("Scripts", "python.exe") : path.join("bin", "python")
);
const python = existsSync(venvPython) ? venvPython : process.platform === "win32" ? "python" : "python3";

const STEPS = [
  { name: "pytest", command: python, args: ["-m", "pytest", "tests/", "-q"] },
  { name: "typecheck", command: process.execPath, args: ["node_modules/typescript/bin/tsc", "--noEmit"] },
  { name: "unit", command: process.execPath, args: ["scripts/run-unit.mjs"] },
  { name: "build", command: process.execPath, args: ["node_modules/next/dist/bin/next", "build"] },
  { name: "e2e", command: process.execPath, args: ["scripts/run-e2e.mjs"] }
];

function runStep(step) {
  console.log(`\n########## ${step.name} ##########`);
  const child = spawn(step.command, step.args, {
    cwd: root,
    stdio: "inherit",
    windowsHide: true,
    // The package is importable from src/ without being installed.
    env: { ...process.env, PYTHONPATH: [path.join(root, "src"), process.env.PYTHONPATH].filter(Boolean).join(path.delimiter) }
  });
  return new Promise((resolve) => child.once("exit", (code) => resolve(code ?? 1)));
}

const failed = [];
for (const step of STEPS) {
  const code = await runStep(step);
  if (code !== 0) failed.push(step.name);
}

if (failed.length) {
  console.error(`\nFailed: ${failed.join(", ")}`);
  process.exitCode = 1;
} else {
  console.log(`\nAll ${STEPS.length} steps passed.`);
}
