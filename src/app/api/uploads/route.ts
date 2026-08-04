import { promises as fs } from "node:fs";
import path from "node:path";

import { apiError, internalError } from "@/lib/apiResponse";
import { ensureLocalDirs, makeId, safeUploadDir, writeJson } from "@/lib/localStore";
import {
  classifyUpload,
  maxUploadBytes,
  readUploads,
  removeIncompleteUpload,
  type UploadMetadata
} from "@/lib/uploads";
import { NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET() {
  try {
    await ensureLocalDirs();
    return NextResponse.json({ uploads: await readUploads() });
  } catch (error) {
    return internalError("uploads_read_failed", error, "GET /api/uploads");
  }
}

export async function POST(request: Request) {
  let uploadId = "";
  const limit = maxUploadBytes();
  try {
    // Reject before formData() buffers the whole body into memory: a multi
    // gigabyte POST would otherwise exhaust the process before it could 413.
    // Content-length is client-supplied, so the post-parse check below stays
    // authoritative.
    const declaredLength = Number(request.headers.get("content-length"));
    if (Number.isFinite(declaredLength) && declaredLength > limit) {
      return apiError("file_too_large");
    }

    const formData = await request.formData();
    const entry = formData.get("file");
    if (!(entry instanceof File)) {
      return apiError("file_required");
    }
    if (entry.size === 0) {
      return apiError("file_empty");
    }
    if (entry.size > limit) {
      return apiError("file_too_large");
    }
    const { extension, mediaType } = classifyUpload(entry.name);
    await ensureLocalDirs();
    uploadId = makeId("upload");
    const uploadDir = safeUploadDir(uploadId);
    await fs.mkdir(uploadDir, { recursive: false });
    const sourceName = `source${extension}`;
    await fs.writeFile(path.join(uploadDir, sourceName), new Uint8Array(await entry.arrayBuffer()), {
      flag: "wx"
    });
    const metadata: UploadMetadata = {
      upload_id: uploadId,
      original_name: path.basename(entry.name),
      extension,
      media_type: mediaType,
      mime_type: entry.type || "application/octet-stream",
      size_bytes: entry.size,
      created_at: new Date().toISOString(),
      source_path: sourceName,
      features_source: "synthetic_placeholder"
    };
    await writeJson(path.join(uploadDir, "metadata.json"), metadata);
    return NextResponse.json({ upload: metadata }, { status: 201 });
  } catch (error) {
    if (uploadId) await removeIncompleteUpload(uploadId).catch(() => undefined);
    return internalError("upload_failed", error, "POST /api/uploads");
  }
}
