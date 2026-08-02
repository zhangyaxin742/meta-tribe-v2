import { promises as fs } from "node:fs";
import path from "node:path";

import { expect, test } from "@playwright/test";

import { startRun, statusChip, uploadFixture, watchForProblems } from "./helpers";

/**
 * Runs under BRAINENCODER_LAUNCH_PROFILE=test_hold with a spawn delay, so the
 * pending window is wide enough to observe and the running state persists
 * until this test releases it. See scripts/run-e2e.mjs.
 */
test("observes pending, then running, then completed, surviving reloads", async ({ page }) => {
  const problems = watchForProblems(page);

  await uploadFixture(page);
  const runId = await startRun(page);
  await page.goto(`/runs/${runId}`);

  // The spawn is deferred, so pending is a real state rather than a gap
  // between two writes inside one request. The timeout absorbs the first
  // render, which shows "loading" until the initial fetch resolves.
  await expect(statusChip(page)).toHaveText("pending", { timeout: 15_000 });
  await page.reload();
  await expect(statusChip(page)).toHaveText("pending");

  // The fixture holds here until the sentinel appears.
  await expect(statusChip(page)).toHaveText("running", { timeout: 30_000 });
  await page.reload();
  await expect(statusChip(page)).toHaveText("running");

  await fs.writeFile(path.join(process.cwd(), "runs", runId, "release"), "", "utf-8");

  await expect(statusChip(page)).toHaveText("completed", { timeout: 30_000 });
  await page.reload();
  await expect(statusChip(page)).toHaveText("completed");

  problems.assertClean();
});
