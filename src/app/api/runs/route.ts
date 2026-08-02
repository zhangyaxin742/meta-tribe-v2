import { apiError, internalError } from "@/lib/apiResponse";
import { ensureLocalDirs, makeId } from "@/lib/localStore";
import { launchSyntheticRun } from "@/lib/runLauncher";
import { readRuns } from "@/lib/runReader";
import { isWorkerBackend, parseRunRequest } from "@/lib/runRequest";
import { readUpload } from "@/lib/uploads";
import { launchWorkerRun } from "@/lib/workerLauncher";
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
    const payload = (await request.json()) as Record<string, unknown>;
    if (typeof payload.upload_id !== "string" || !payload.upload_id) {
      return apiError("upload_id_required");
    }

    const parsed = parseRunRequest(payload);
    if (!parsed.ok) {
      if (parsed.code === "invalid_backend") return apiError("invalid_backend");
      if (parsed.code === "license_required") return apiError("license_required");
      return apiError("invalid_overrides");
    }

    const upload = await readUpload(payload.upload_id);
    if (!upload) return apiError("upload_not_found");

    await ensureLocalDirs();
    const runId = makeId("run");
    const backend = parsed.value.backend;

    // Worker-owned backends produce cortical predictions and go through the
    // queue. The synthetic path keeps its own CLI: its output is 64 arbitrary
    // channels with no anatomy, so it has no manifest to publish.
    const result = isWorkerBackend(backend)
      ? await launchWorkerRun(runId, upload, parsed.value)
      : await launchSyntheticRun(
          runId,
          upload,
          parsed.value.backend === "synthetic" ? parsed.value.overrides : ({} as never)
        );

    return NextResponse.json(
      { run_id: result.runId, status: result.status, backend },
      { status: 202 }
    );
  } catch (error) {
    if (error instanceof SyntaxError) return apiError("invalid_json");
    return internalError("run_start_failed", error, "POST /api/runs");
  }
}
