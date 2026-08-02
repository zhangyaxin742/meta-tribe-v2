import { expect, test } from "@playwright/test";

import { startRun, statusChip, uploadFixture, watchForProblems } from "./helpers";

/** Runs under BRAINENCODER_LAUNCH_PROFILE=test_fail. See scripts/run-e2e.mjs. */
test("shows a stable failure reason that survives a reload", async ({ page, request }) => {
  const problems = watchForProblems(page);

  await uploadFixture(page);
  const runId = await startRun(page);
  await page.goto(`/runs/${runId}`);

  await expect(statusChip(page)).toHaveText("failed", { timeout: 30_000 });
  const banner = page.getByText(/^Run failed:/);
  await expect(banner).toBeVisible();
  const reason = await banner.textContent();

  await page.reload();
  await expect(statusChip(page)).toHaveText("failed");
  await expect(banner).toHaveText(reason as string);

  // The reason is allowlisted copy, not the interpreter's message, and
  // stderr.log is not a served artifact.
  expect(reason).toContain("The run process exited before completing.");
  expect(reason).not.toMatch(/python|Traceback|[A-Za-z]:\\/i);

  const stderrResponse = await request.get(`/api/runs/${runId}/artifacts/stderr.log`);
  expect(stderrResponse.status()).toBe(404);

  problems.assertClean();
});
