import { expect, test } from "@playwright/test";

import {
  assertNoHorizontalOverflow,
  startRun,
  statusChip,
  uploadFixture,
  watchForProblems
} from "./helpers";

test("uploads a stimulus, completes a synthetic run, and serves safe artifacts", async ({
  page,
  request
}) => {
  const problems = watchForProblems(page);

  await uploadFixture(page);
  const runId = await startRun(page, 2);
  await page.goto(`/runs/${runId}`);

  await expect(statusChip(page)).toHaveText("completed", { timeout: 120_000 });
  await expect(page.getByText("summary.json", { exact: true })).toBeVisible();
  await expect(page.getByText("No", { exact: true })).toBeVisible();

  // The completed run must survive a reload rather than depending on the
  // polling state the first visit built up.
  await page.reload();
  await expect(statusChip(page)).toHaveText("completed");
  await expect(page.getByText("summary.json", { exact: true })).toBeVisible();

  // First contact with the artifact route in a given dev server can 404 while
  // Next is still compiling it, even though the same request cycle just read
  // summary.json to render the page. Poll rather than assert once; a genuine
  // missing artifact still fails, just after the retries.
  const artifactUrl = `/api/runs/${runId}/artifacts/summary.json`;
  await expect
    .poll(async () => (await request.get(artifactUrl)).status(), { timeout: 15_000 })
    .toBe(200);

  const artifactResponse = await request.get(artifactUrl);
  expect(artifactResponse.headers()["x-content-type-options"]).toBe("nosniff");
  expect(JSON.parse(await artifactResponse.text())).toMatchObject({
    status: "completed",
    data_source: "synthetic",
    validated_on_real_fmri: false
  });

  problems.assertClean();
});

test("renders the dashboard and a run detail page without horizontal overflow", async ({ page }) => {
  const problems = watchForProblems(page);

  await uploadFixture(page);
  const runId = await startRun(page, 2);

  for (const width of [1440, 768]) {
    await page.goto("/");
    await assertNoHorizontalOverflow(page, width);
    await page.goto(`/runs/${runId}`);
    await assertNoHorizontalOverflow(page, width);
  }

  problems.assertClean();
});
