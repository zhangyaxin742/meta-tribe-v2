import { apiError, internalError } from "@/lib/apiResponse";
import { ensureLocalDirs, makeId } from "@/lib/localStore";
import { launchSyntheticRun } from "@/lib/runLauncher";
import { readRuns } from "@/lib/runReader";
import { parseRunOverrides } from "@/lib/runOverrides";
import { readUpload } from "@/lib/uploads";
import { NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET() {
  try {
    await ensureLocalDirs();
    return NextResponse.json({ runs: await readRuns() });
  } catch (error) {
    return internalError("runs_read_failed", error, "GET /api/runs");
  }
}

export async function POST(request: Request) {
  try {
    const payload = (await request.json()) as {
      upload_id?: unknown;
      overrides?: unknown;
    };
    if (typeof payload.upload_id !== "string" || !payload.upload_id) {
      return apiError("upload_id_required");
    }
    const overrides = parseRunOverrides(payload.overrides);
    if (!overrides.ok) return apiError("invalid_overrides");

    const upload = await readUpload(payload.upload_id);
    if (!upload) return apiError("upload_not_found");

    await ensureLocalDirs();
    const runId = makeId("run");
    const result = await launchSyntheticRun(runId, upload, overrides.value);
    return NextResponse.json(
      { run_id: result.runId, status: result.status, data_source: "synthetic" },
      { status: 202 }
    );
  } catch (error) {
    if (error instanceof SyntaxError) return apiError("invalid_json");
    return internalError("run_start_failed", error, "POST /api/runs");
  }
}
