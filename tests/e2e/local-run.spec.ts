import { expect, test } from "@playwright/test";

test("uploads a stimulus, completes a synthetic run, and serves safe artifacts", async ({
  page,
  request
}) => {
  const consoleErrors: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "error") consoleErrors.push(message.text());
  });

  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Local synthetic fMRI encoder lab" })).toBeVisible();
  await page.getByLabel("Local text, audio, or video file").setInputFiles({
    name: "fixture.txt",
    mimeType: "text/plain",
    buffer: Buffer.from("A deterministic synthetic upload fixture.", "utf-8")
  });
  await page.getByRole("button", { name: "Upload", exact: true }).click();
  await expect(page.getByText(/Uploaded fixture\.txt/)).toBeVisible();

  await page.getByLabel("Epochs").fill("2");
  await page.getByRole("button", { name: "Start run", exact: true }).click();
  await expect(page.getByText(/Started run run_/)).toBeVisible();
  const runLink = page.locator('a[href^="/runs/run_"]').first();
  const href = await runLink.getAttribute("href");
  expect(href).toBeTruthy();
  await page.goto(href as string);

  await expect(page.getByText("completed", { exact: true })).toBeVisible({ timeout: 120_000 });
  await expect(page.getByText("summary.json", { exact: true })).toBeVisible();
  await expect(page.getByText("No", { exact: true })).toBeVisible();

  const runId = href?.split("/").at(-1);
  expect(runId).toBeTruthy();
  const artifactResponse = await request.get(`/api/runs/${runId}/artifacts/summary.json`);
  expect(artifactResponse.status()).toBe(200);
  expect(artifactResponse.headers()["x-content-type-options"]).toBe("nosniff");
  const summary = JSON.parse(await artifactResponse.text()) as {
    status: string;
    data_source: string;
    validated_on_real_fmri: boolean;
  };
  expect(summary).toMatchObject({
    status: "completed",
    data_source: "synthetic",
    validated_on_real_fmri: false
  });

  const traversalResponse = await request.get(
    `/api/runs/${runId}/artifacts/..%5C..%5Cpackage.json`
  );
  expect(traversalResponse.status()).toBe(400);
  expect(consoleErrors).toEqual([]);
});

test("returns structured JSON for invalid uploads and missing runs", async ({ request }) => {
  const uploadResponse = await request.post("/api/uploads", {
    multipart: {
      file: {
        name: "fixture.exe",
        mimeType: "application/octet-stream",
        buffer: Buffer.from("not executable", "utf-8")
      }
    }
  });
  expect(uploadResponse.status()).toBe(415);
  await expect(uploadResponse.json()).resolves.toMatchObject({
    error: { code: "unsupported_file_type" }
  });

  const missingResponse = await request.get("/api/runs/run_missing");
  expect(missingResponse.status()).toBe(404);
  await expect(missingResponse.json()).resolves.toMatchObject({
    error: { code: "run_not_found" }
  });
});
