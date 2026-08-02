import { spawn } from "node:child_process";
import { readdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const rootDir = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const unitDir = path.join(rootDir, "tests", "unit");

// Pass an explicit file list: shell globbing is not dependable on Windows.
const specs = readdirSync(unitDir)
  .filter((name) => name.endsWith(".test.ts"))
  .map((name) => path.join(unitDir, name))
  .sort();

if (specs.length === 0) {
  console.error("No unit specs found in tests/unit.");
  process.exit(1);
}

// The specs are ESM but package.json has no "type" field, which Next relies
// on staying absent. Node infers correctly and only the notice is noise.
const child = spawn(process.execPath, ["--disable-warning=MODULE_TYPELESS_PACKAGE_JSON", "--test", ...specs], {
  cwd: rootDir,
  stdio: "inherit"
});

child.on("exit", (code, signal) => {
  process.exit(signal ? 1 : (code ?? 1));
});
