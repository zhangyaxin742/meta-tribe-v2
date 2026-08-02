import { jsonError } from "@/lib/apiResponse";
import { ensureLocalDirs, makeId } from "@/lib/localStore";
import { launchSyntheticRun, type RunOverrides } from "@/lib/runLauncher";
import { readRuns } from "@/lib/runReader";
import { readUpload } from "@/lib/uploads";
import { NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET() {
  try {
    await ensureLocalDirs();
    return NextResponse.json({ runs: await readRuns() });
  } catch (error) {
    return jsonError(500, "runs_read_failed", `Could not read runs: ${String(error)}`);
  }
}

export async function POST(request: Request) {
  try {
    const payload = (await request.json()) as {
      upload_id?: unknown;
      overrides?: unknown;
    };
    if (typeof payload.upload_id !== "string" || !payload.upload_id) {
      return jsonError(400, "upload_id_required", "A valid upload_id is required.");
    }
    const upload = await readUpload(payload.upload_id);
    if (!upload) return jsonError(404, "upload_not_found", "Upload not found.");
    const overrides =
      payload.overrides && typeof payload.overrides === "object"
        ? (payload.overrides as RunOverrides)
        : {};
    await ensureLocalDirs();
    const runId = makeId("run");
    const result = await launchSyntheticRun(runId, upload, overrides);
    return NextResponse.json(
      { run_id: result.runId, status: result.status, data_source: "synthetic" },
      { status: 202 }
    );
  } catch (error) {
    const message = error instanceof Error ? error.message : "Run could not start.";
    if (error instanceof SyntaxError) {
      return jsonError(400, "invalid_json", "Request body must be valid JSON.");
    }
    return jsonError(500, "run_start_failed", message);
  }
}
