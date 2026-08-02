import { promises as fs } from "node:fs";
import path from "node:path";

import { jsonError } from "@/lib/apiResponse";
import { ensureLocalDirs, makeId, safeUploadDir, writeJson } from "@/lib/localStore";
import {
  classifyUpload,
  MAX_UPLOAD_BYTES,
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
    return jsonError(500, "uploads_read_failed", `Could not read uploads: ${String(error)}`);
  }
}

export async function POST(request: Request) {
  let uploadId = "";
  try {
    const formData = await request.formData();
    const entry = formData.get("file");
    if (!(entry instanceof File)) {
      return jsonError(400, "file_required", "Choose one file to upload.");
    }
    if (entry.size === 0) {
      return jsonError(400, "file_empty", "The selected file is empty.");
    }
    if (entry.size > MAX_UPLOAD_BYTES) {
      return jsonError(413, "file_too_large", "Uploads must be 100 MB or smaller.");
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
    const message = error instanceof Error ? error.message : "Upload failed.";
    const status = message.startsWith("Unsupported file type") ? 415 : 500;
    return jsonError(status, status === 415 ? "unsupported_file_type" : "upload_failed", message);
  }
}
