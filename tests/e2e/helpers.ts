import { expect, type Page } from "@playwright/test";

export type PageProblems = {
  /** Fails the assertion with the collected detail rather than a bare count. */
  assertClean(): void;
};

/**
 * Watches a page for console errors, uncaught exceptions, and failed requests.
 *
 * Intentional-failure probes must go through `request.` rather than `page.`,
 * so anything these listeners collect is a genuine defect.
 */
export function watchForProblems(page: Page): PageProblems {
  const consoleErrors: string[] = [];
  const pageErrors: string[] = [];
  const failedRequests: string[] = [];
  const badResponses: string[] = [];

  page.on("console", (message) => {
    if (message.type() === "error") consoleErrors.push(message.text());
  });
  page.on("pageerror", (error) => {
    pageErrors.push(error.message);
  });
  page.on("requestfailed", (request) => {
    failedRequests.push(`${request.method()} ${request.url()}: ${request.failure()?.errorText}`);
  });
  page.on("response", (response) => {
    if (response.status() >= 400) {
      badResponses.push(`${response.status()} ${response.url()}`);
    }
  });

  return {
    assertClean() {
      expect(pageErrors, "uncaught page exceptions").toEqual([]);
      expect(consoleErrors, "console errors").toEqual([]);
      expect(failedRequests, "failed requests").toEqual([]);
      expect(badResponses, "responses with a 4xx/5xx status").toEqual([]);
    }
  };
}

export const TEXT_FIXTURE = {
  name: "fixture.txt",
  mimeType: "text/plain",
  buffer: Buffer.from("A deterministic synthetic upload fixture.", "utf-8")
};

/** Uploads the text fixture and returns once the dashboard confirms it. */
export async function uploadFixture(page: Page) {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Local synthetic fMRI encoder lab" })).toBeVisible();
  await page.getByLabel("Local text, audio, or video file").setInputFiles(TEXT_FIXTURE);
  await page.getByRole("button", { name: "Upload", exact: true }).click();
  await expect(page.getByText(/Uploaded fixture\.txt/)).toBeVisible();
}

/**
 * Starts a run from the dashboard and returns its id.
 *
 * The id comes from the confirmation message, not from the first row of the
 * runs table: the table refreshes asynchronously, so its first link can still
 * be a previous run.
 */
export async function startRun(page: Page, epochs = 2) {
  await page.getByLabel("Epochs").fill(String(epochs));
  await page.getByRole("button", { name: "Start run", exact: true }).click();

  const confirmation = page.getByText(/^Started run run_/);
  await expect(confirmation).toBeVisible();
  const runId = (await confirmation.textContent())?.match(/(run_[A-Za-z0-9_]+)/)?.[1];
  expect(runId, "could not read the run id from the confirmation message").toBeTruthy();
  return runId as string;
}

/** Reads the status chip in the run-detail header. */
export function statusChip(page: Page) {
  return page.locator("header.topbar span.status");
}

/** Asserts the document does not scroll sideways at the given width. */
export async function assertNoHorizontalOverflow(page: Page, width: number) {
  await page.setViewportSize({ width, height: 900 });
  const overflows = await page.evaluate(() => {
    const root = document.scrollingElement ?? document.documentElement;
    return root.scrollWidth > window.innerWidth + 1;
  });
  expect(overflows, `the page scrolls horizontally at ${width}px`).toBe(false);
}
