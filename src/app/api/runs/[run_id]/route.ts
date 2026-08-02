import { jsonError } from "@/lib/apiResponse";
import { pathIsDirectory, safeRunDir } from "@/lib/localStore";
import { readRun } from "@/lib/runReader";
import { NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

type Context = { params: Promise<{ run_id: string }> };

export async function GET(_request: Request, context: Context) {
  try {
    const { run_id: runId } = await context.params;
    const runDir = safeRunDir(runId);
    if (!(await pathIsDirectory(runDir))) {
      return jsonError(404, "run_not_found", "Run not found.");
    }
    return NextResponse.json({ run: await readRun(runId) });
  } catch (error) {
    const message = error instanceof Error ? error.message : "Could not read run.";
    const status = message.startsWith("Invalid run id") ? 400 : 500;
    return jsonError(status, status === 400 ? "invalid_run_id" : "run_read_failed", message);
  }
}
