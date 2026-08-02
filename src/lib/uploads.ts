import { promises as fs } from "node:fs";
import path from "node:path";

import { UnsupportedUploadError } from "./apiErrors.ts";
import {
  listDirectoryNames,
  pathIsFile,
  readJson,
  safeUploadDir,
  UPLOADS_DIR
} from "./localStore.ts";

const DEFAULT_MAX_UPLOAD_BYTES = 100 * 1024 * 1024;

/**
 * Upload ceiling. Overridable outside a production build so a browser test can
 * exercise the 413 path with a few kilobytes instead of 100 MB.
 */
export function maxUploadBytes() {
  if (process.env.NODE_ENV === "production") return DEFAULT_MAX_UPLOAD_BYTES;
  const raw = Number(process.env.BRAINENCODER_MAX_UPLOAD_BYTES);
  if (!Number.isInteger(raw) || raw <= 0) return DEFAULT_MAX_UPLOAD_BYTES;
  return Math.min(raw, DEFAULT_MAX_UPLOAD_BYTES);
}

const MEDIA_TYPES = {
  ".txt": "text",
  ".md": "text",
  ".wav": "audio",
  ".mp3": "audio",
  ".m4a": "audio",
  ".mp4": "video",
  ".mov": "video",
  ".webm": "video"
} as const;

export type MediaType = (typeof MEDIA_TYPES)[keyof typeof MEDIA_TYPES];

export type UploadMetadata = {
  upload_id: string;
  original_name: string;
  extension: string;
  media_type: MediaType;
  mime_type: string;
  size_bytes: number;
  created_at: string;
  source_path: string;
  features_source: "synthetic_placeholder";
};

export function classifyUpload(filename: string) {
  const extension = path.extname(filename).toLowerCase();
  const mediaType = MEDIA_TYPES[extension as keyof typeof MEDIA_TYPES];
  if (!mediaType) {
    throw new UnsupportedUploadError();
  }
  return { extension, mediaType };
}

export async function readUpload(uploadId: string) {
  const uploadDir = safeUploadDir(uploadId);
  const metadata = await readJson<UploadMetadata>(path.join(uploadDir, "metadata.json"));
  if (!metadata || metadata.upload_id !== uploadId) return null;
  if (!(await pathIsFile(path.join(uploadDir, metadata.source_path)))) return null;
  return metadata;
}

export async function readUploads() {
  const names = await listDirectoryNames(UPLOADS_DIR);
  const uploads = await Promise.all(names.map((name) => readUpload(name)));
  return uploads
    .filter((upload): upload is UploadMetadata => upload !== null)
    .sort((a, b) => b.created_at.localeCompare(a.created_at));
}

export async function removeIncompleteUpload(uploadId: string) {
  const uploadDir = safeUploadDir(uploadId);
  await fs.rm(uploadDir, { force: true, recursive: true });
}
