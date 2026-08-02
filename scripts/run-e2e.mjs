import { spawn, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const root = new URL("../", import.meta.url);
const nextBin = fileURLToPath(new URL("../node_modules/next/dist/bin/next", import.meta.url));
const playwrightBin = fileURLToPath(
  new URL("../node_modules/@playwright/test/cli.js", import.meta.url)
);

/**
 * A launch profile is chosen by the server's environment, not per request, so
 * each group needs its own dev server. Playwright's projects[].use cannot set
 * server env, hence the sequential groups here.
 */
const GROUPS = [
  {
    name: "synthetic",
    env: {},
    specs: ["tests/e2e/local-run.spec.ts"]
  },
  {
    name: "contracts",
    env: { BRAINENCODER_MAX_UPLOAD_BYTES: "4096" },
    specs: ["tests/e2e/api-contracts.spec.ts"]
  },
  {
    name: "hold",
    // Generous: the dev server compiles /runs/[run_id] on first navigation,
    // and the pending window has to outlast that or it cannot be observed.
    env: { BRAINENCODER_LAUNCH_PROFILE: "test_hold", BRAINENCODER_SPAWN_DELAY_MS: "9000" },
    specs: ["tests/e2e/run-states.spec.ts"]
  },
  {
    name: "fail",
    env: { BRAINENCODER_LAUNCH_PROFILE: "test_fail" },
    specs: ["tests/e2e/run-failure.spec.ts"]
  }
];

const only = process.argv[2];
const selected = only ? GROUPS.filter((group) => group.name === only) : GROUPS;
if (!selected.length) {
  console.error(`Unknown group "${only}". Known: ${GROUPS.map((g) => g.name).join(", ")}`);
  process.exit(1);
}

function run(command, args, options) {
  return spawn(command, args, { cwd: root, windowsHide: true, ...options });
}

async function waitForServer(server) {
  for (let attempt = 0; attempt < 240; attempt += 1) {
    if (server.exitCode !== null) throw new Error(`Next exited with code ${server.exitCode}.`);
    try {
      const response = await fetch("http://127.0.0.1:3000/");
      if (response.ok) return;
    } catch {
      // The server is still starting.
    }
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
  throw new Error("Next did not become ready within 60 seconds.");
}

/** Resolves once nothing answers on the port, so the next group cannot reuse a stale server. */
async function waitForPortFree() {
  for (let attempt = 0; attempt < 60; attempt += 1) {
    try {
      await fetch("http://127.0.0.1:3000/", { signal: AbortSignal.timeout(1_000) });
    } catch {
      return;
    }
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
  throw new Error("Port 3000 is still serving after the previous group was stopped.");
}

async function stopServer(server) {
  if (server.pid !== undefined && server.exitCode === null) {
    // next dev spawns worker children. On Windows SIGTERM reaches only the
    // launcher, leaving a worker holding port 3000 - the next group then
    // silently ran against the previous group's launch profile.
    if (process.platform === "win32") {
      spawnSync("taskkill", ["/pid", String(server.pid), "/t", "/f"], { stdio: "ignore" });
    } else {
      server.kill("SIGTERM");
    }
    await Promise.race([
      new Promise((resolve) => server.once("exit", resolve)),
      new Promise((resolve) => setTimeout(resolve, 5_000))
    ]);
    if (server.exitCode === null && process.platform !== "win32") server.kill("SIGKILL");
  }
  await waitForPortFree();
}

async function runGroup(group) {
  console.log(`\n=== e2e group: ${group.name} ===`);
  await waitForPortFree();
  const server = run(
    process.execPath,
    [nextBin, "dev", "--hostname", "127.0.0.1", "--port", "3000"],
    { stdio: "ignore", env: { ...process.env, ...group.env } }
  );

  try {
    await waitForServer(server);
    const tests = run(process.execPath, [playwrightBin, "test", ...group.specs], {
      env: { ...process.env, ...group.env, PLAYWRIGHT_EXTERNAL_SERVER: "1" },
      stdio: "inherit"
    });
    return await new Promise((resolve) => tests.once("exit", (code) => resolve(code ?? 1)));
  } catch (error) {
    console.error(error instanceof Error ? error.message : String(error));
    return 1;
  } finally {
    await stopServer(server);
  }
}

let exitCode = 0;
const failures = [];
for (const group of selected) {
  const code = await runGroup(group);
  if (code !== 0) {
    exitCode = code;
    failures.push(group.name);
  }
}

if (failures.length) console.error(`\nFailing e2e groups: ${failures.join(", ")}`);
process.exitCode = exitCode;
