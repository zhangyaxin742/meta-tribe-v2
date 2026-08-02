import { spawn, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const root = new URL("../", import.meta.url);
const nextBin = fileURLToPath(new URL("../node_modules/next/dist/bin/next", import.meta.url));
const playwrightBin = fileURLToPath(
  new URL("../node_modules/@playwright/test/cli.js", import.meta.url)
);

function run(command, args, options) {
  return spawn(command, args, { cwd: root, windowsHide: true, ...options });
}

async function waitForServer(server) {
  for (let attempt = 0; attempt < 120; attempt += 1) {
    if (server.exitCode !== null) throw new Error(`Next exited with code ${server.exitCode}.`);
    try {
      const response = await fetch("http://127.0.0.1:3000/");
      if (response.ok) return;
    } catch {
      // The server is still starting.
    }
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
  throw new Error("Next did not become ready within 30 seconds.");
}

async function stopServer(server) {
  if (server.exitCode !== null || server.pid === undefined) return;
  server.kill("SIGTERM");
  const exited = await Promise.race([
    new Promise((resolve) => server.once("exit", () => resolve(true))),
    new Promise((resolve) => setTimeout(() => resolve(false), 5_000))
  ]);
  if (!exited && process.platform === "win32") {
    spawnSync("taskkill", ["/pid", String(server.pid), "/t", "/f"], { stdio: "ignore" });
  } else if (!exited) {
    server.kill("SIGKILL");
  }
}

const server = run(process.execPath, [nextBin, "dev", "--hostname", "127.0.0.1", "--port", "3000"], {
  stdio: "ignore"
});

let exitCode = 1;
try {
  await waitForServer(server);
  const tests = run(process.execPath, [playwrightBin, "test"], {
    env: { ...process.env, PLAYWRIGHT_EXTERNAL_SERVER: "1" },
    stdio: "inherit"
  });
  exitCode = await new Promise((resolve) => tests.once("exit", (code) => resolve(code ?? 1)));
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
} finally {
  await stopServer(server);
}

process.exitCode = exitCode;
