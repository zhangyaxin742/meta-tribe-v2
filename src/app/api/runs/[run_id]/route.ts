import { apiError, internalError } from "@/lib/apiResponse";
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
      return apiError("run_not_found");
    }
    return NextResponse.json({ run: await readRun(runId) });
  } catch (error) {
    return internalError("run_read_failed", error, "GET /api/runs/[run_id]");
  }
}
