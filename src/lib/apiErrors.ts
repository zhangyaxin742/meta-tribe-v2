/**
 * Every error the API is allowed to describe to a client.
 *
 * Status and message both live here, so a call site can only choose a code -
 * it has no way to pass an Error.message, a filesystem path, or an
 * interpreter path through to the browser.
 */
export const API_ERRORS = {
  invalid_json: { status: 400, message: "Request body must be valid JSON." },
  upload_id_required: { status: 400, message: "A valid upload_id is required." },
  invalid_overrides: {
    status: 400,
    message: "Run overrides must be whole numbers inside the documented range."
  },
  invalid_backend: { status: 400, message: "Choose a supported inference backend." },
  license_required: {
    status: 400,
    message: "Official inference requires acknowledging the non-commercial licence."
  },
  invalid_run_id: { status: 400, message: "Run id is not valid." },
  invalid_upload_id: { status: 400, message: "Upload id is not valid." },
  invalid_artifact_path: { status: 400, message: "Artifact path is not valid." },
  file_required: { status: 400, message: "Choose one file to upload." },
  file_empty: { status: 400, message: "The selected file is empty." },
  file_too_large: { status: 413, message: "Uploads must be 100 MB or smaller." },
  unsupported_file_type: {
    status: 415,
    message: "Use a .txt, .md, .wav, .mp3, .m4a, .mp4, .mov, or .webm file."
  },
  upload_not_found: { status: 404, message: "Upload not found." },
  run_not_found: { status: 404, message: "Run not found." },
  artifact_not_found: { status: 404, message: "Artifact not found." },
  uploads_read_failed: { status: 500, message: "Uploads could not be read." },
  runs_read_failed: { status: 500, message: "Runs could not be read." },
  run_read_failed: { status: 500, message: "Run could not be read." },
  run_start_failed: { status: 500, message: "Run could not start." },
  run_process_error: { status: 500, message: "The run process could not be started." },
  run_exited_nonzero: { status: 500, message: "The run process exited before completing." },
  upload_failed: { status: 500, message: "Upload could not be stored." },
  artifact_read_failed: { status: 500, message: "Artifact could not be read." },
  readiness_failed: { status: 500, message: "Readiness could not be checked." }
} as const;

export type ApiErrorCode = keyof typeof API_ERRORS;

export function isApiErrorCode(value: unknown): value is ApiErrorCode {
  return typeof value === "string" && Object.hasOwn(API_ERRORS, value);
}

/** Thrown when an identifier or artifact path fails validation. */
export class UnsafePathError extends Error {
  readonly code: ApiErrorCode;

  constructor(code: ApiErrorCode) {
    super(API_ERRORS[code].message);
    this.name = "UnsafePathError";
    this.code = code;
  }
}

/** Thrown when an upload's extension is outside the allowlist. */
export class UnsupportedUploadError extends Error {
  readonly code: ApiErrorCode = "unsupported_file_type";

  constructor() {
    super(API_ERRORS.unsupported_file_type.message);
    this.name = "UnsupportedUploadError";
  }
}

export function errorCodeOf(error: unknown): ApiErrorCode | null {
  if (error instanceof UnsafePathError || error instanceof UnsupportedUploadError) {
    return error.code;
  }
  return null;
}
