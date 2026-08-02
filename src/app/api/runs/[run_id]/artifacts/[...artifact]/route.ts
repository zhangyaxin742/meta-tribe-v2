import { createReadStream, promises as fs } from "node:fs";
import path from "node:path";

import { apiError, internalError } from "@/lib/apiResponse";
import { safeArtifactPath } from "@/lib/localStore";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

type Context = { params: Promise<{ run_id: string; artifact: string[] }> };

function fileStream(filePath: string) {
  const source = createReadStream(filePath);
  return new ReadableStream<Uint8Array>({
    start(controller) {
      source.on("data", (chunk) => controller.enqueue(new Uint8Array(chunk as Buffer)));
      source.on("end", () => controller.close());
      source.on("error", (error) => controller.error(error));
    },
    cancel() {
      source.destroy();
    }
  });
}

export async function GET(_request: Request, context: Context) {
  try {
    const { run_id: runId, artifact } = await context.params;
    if (!artifact.length) return apiError("artifact_not_found");
    const filePath = safeArtifactPath(runId, artifact);
    if (filePath === null) return apiError("artifact_not_found");
    const stat = await fs.stat(filePath);
    if (!stat.isFile()) return apiError("artifact_not_found");
    const filename = path.basename(filePath).replaceAll('"', "");
    return new Response(fileStream(filePath), {
      headers: {
        "cache-control": "no-store",
        "content-disposition": `attachment; filename="${filename}"`,
        "content-length": String(stat.size),
        "content-type": "application/octet-stream",
        "x-content-type-options": "nosniff"
      }
    });
  } catch (error) {
    const errno = (error as NodeJS.ErrnoException).code;
    if (errno === "ENOENT" || errno === "ENOTDIR") return apiError("artifact_not_found");
    return internalError("artifact_read_failed", error, "GET /api/runs/[run_id]/artifacts");
  }
}
