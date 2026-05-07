<proposed_plan>
# Build Plan: BrainEncoder-0 Local Fullstack Research App

## Summary

Build a local-only fullstack app around the existing PRD, expanding the first slice from CLI-only to a simple web dashboard.

Chosen defaults:
- Stack: `Next.js + Python`
- Runtime: local dev only, no auth, no hosted deployment
- Upload behavior: accept/store local media metadata and generate deterministic synthetic features, not real encoders yet
- Job execution: Next.js launches Python training/eval as subprocesses and reads local run artifacts

The app will let a user upload a stimulus file, create a synthetic run from that upload metadata, start/monitor training, inspect metrics/artifacts, and see clear warnings that outputs are synthetic and not validated fMRI predictions.

## Key Changes

### App Structure

- Scaffold a Next.js app in the repo root with TypeScript, App Router, simple CSS/Tailwind styling, and local API routes.
- Scaffold a Python package for `brainencoder` with the PRD-defined model/data/training/metrics/artifact contracts.
- Use local filesystem storage:
  - `uploads/` for uploaded stimulus files and metadata.
  - `runs/` for training artifacts.
  - `configs/` for default synthetic configs.
  - Keep raw uploads and run outputs gitignored.

### Web UX

- Main screen: research dashboard with three areas:
  - Upload panel: file picker, accepted file types, validation result, synthetic-feature warning.
  - Run launcher: selected upload, editable small config fields, start button.
  - Runs table: status, created time, data source, final MSE/Pearson, artifact links.
- Run detail page:
  - Status header with `Synthetic / Not real fMRI validated`.
  - Config summary: modalities, hidden dim, output dim, subject count, feature/target rates.
  - Metrics chart from `metrics.jsonl`.
  - Artifact list: config, summary, checkpoint, predictions.
  - Error/interrupted states with readable failure reasons.
- Required UI states:
  - Empty: no uploads/runs yet.
  - Loading: upload in progress, job running, metrics polling.
  - Success: completed run with metrics/artifacts.
  - Error: upload validation, job failure, missing artifacts.
  - Permission denied: local filesystem write/read failure.
  - Degraded: Python unavailable or job runner unavailable.

### Backend/API

Use Next.js API routes as the local app backend.

Minimum API surface:
- `POST /api/uploads`
  - Accept one local file upload.
  - Validate extension/size.
  - Save file under `uploads/<upload_id>/source.<ext>`.
  - Write `uploads/<upload_id>/metadata.json`.
  - Return upload id, name, size, type, created time, and `features_source: "synthetic_placeholder"`.
- `GET /api/uploads`
  - Return local upload metadata.
- `POST /api/runs`
  - Input: `upload_id`, optional config overrides.
  - Create a run directory and resolved config.
  - Start Python subprocess for synthetic training.
  - Return `run_id` and initial status.
- `GET /api/runs`
  - Return summaries for all local runs.
- `GET /api/runs/:run_id`
  - Return summary, latest metrics, artifact manifest, and failure state.
- `POST /api/runs/:run_id/eval`
  - Run synthetic eval subprocess if checkpoint exists.
- `GET /api/runs/:run_id/artifacts/:name`
  - Serve safe local artifacts from that run only.

Job tracking:
- Store process status in `runs/<run_id>/job.json`.
- Poll metrics and summary from files.
- Do not require a database for v1.
- Do not allow path traversal; every artifact request must resolve inside `runs/<run_id>`.

### Python Backend

Implement the PRD core as original Python code:
- Config validation.
- Synthetic feature generation seeded by config plus upload metadata hash.
- Model modules:
  - layer aggregation
  - modality projectors
  - temporal transformer fusion
  - HRF aligner
  - subject-aware regression head
- Training loop:
  - CPU-compatible fixture defaults.
  - MSE loss.
  - Pearson metric.
  - finite-value checks.
  - periodic `metrics.jsonl` writes.
  - final checkpoint and predictions.
- CLI commands used by the web backend:
  - `brainencoder validate-config <path>`
  - `brainencoder train --config <path>`
  - `brainencoder eval --run <path>`
  - `brainencoder inspect-run <path>`

Important guardrails:
- No import of `tribev2`.
- No load of `facebook/tribev2`.
- No Hugging Face token or external model download.
- Uploaded media is not actually encoded; it only seeds deterministic synthetic placeholder features.
- Every run summary must include:
  - `data_source: "synthetic"`
  - `features_source: "synthetic_placeholder"`
  - `validated_on_real_fmri: false`

## Implementation Steps

1. Scaffold project foundations:
   - Next.js TypeScript app.
   - Python package with `pyproject.toml`.
   - Gitignore entries for `uploads/`, `runs/`, caches, checkpoints, and local envs.
   - README section explaining local-only synthetic research status.

2. Build Python research core:
   - Config dataclasses/schema and sample `configs/synthetic.yaml`.
   - Synthetic dataset generator.
   - Model modules and tensor-shape validation.
   - Metrics and artifact writer.
   - CLI entrypoints.
   - Unit tests and a small smoke-training test.

3. Build local API backend:
   - Upload validation/storage.
   - Run creation and config resolution.
   - Python subprocess launcher using `python -m brainencoder ...`.
   - Run status/artifact readers.
   - Safe artifact download route.
   - Error mapping from subprocess/config/filesystem errors to user-readable API responses.

4. Build web UI:
   - Dashboard layout.
   - Upload panel.
   - Run launcher.
   - Runs table.
   - Run detail view with metrics chart and artifact list.
   - Explicit synthetic/unvalidated warning in dashboard and detail views.

5. Wire and validate end-to-end:
   - Upload a small text/audio/video file.
   - Start a synthetic run.
   - Poll metrics until completion.
   - Inspect summary/artifacts.
   - Confirm no network/model download path is used.

## Test Plan

### Python tests

- Config validation:
  - valid synthetic config passes.
  - invalid output dim fails.
  - mismatched modality dims fail.
  - unwritable artifact path fails cleanly.
- Data generation:
  - same config/upload hash/seed produces identical first batch hash.
  - different upload hash changes generated synthetic features.
- Model:
  - each module preserves expected tensor shapes.
  - HRF alignment shifts/pools to target timeline.
  - subject head selects subject-specific outputs.
- Metrics:
  - Pearson matches numeric fixture.
  - MSE is finite and decreases in smoke test.
- Training:
  - smoke run writes `config.resolved.yaml`, `metrics.jsonl`, `summary.json`, `checkpoints/final.pt`, and `predictions/synthetic_eval.npz`.
  - non-finite loss marks run failed.
  - interrupted run does not claim success.
- Clean-room:
  - tests or static check confirm no `tribev2` import.

### Web/API tests

- Upload:
  - accepted file creates upload metadata.
  - oversized or unsupported file returns a clear error.
  - upload metadata marks synthetic placeholder features.
- Runs:
  - `POST /api/runs` creates a run and starts a subprocess.
  - `GET /api/runs/:id` returns pending/running/completed/failed states.
  - failed subprocess surfaces a useful error.
- Artifacts:
  - valid artifact path downloads/returns file.
  - path traversal attempts are rejected.
  - missing artifact returns 404 with readable copy.
- UI:
  - empty dashboard state renders.
  - upload success updates state.
  - running job shows progress.
  - completed job shows metrics and artifacts.
  - failed job shows failure reason.
  - synthetic/unvalidated warning is visible before and after run creation.

### Manual validation

- Run `npm.cmd run dev` and open the local app.
- Upload one small file.
- Start a synthetic run.
- Watch metrics update.
- Open run detail and confirm final metrics/artifacts.
- Confirm `summary.json` contains synthetic/unvalidated flags.
- Run Python tests and frontend tests/build.

## Assumptions

- This remains a local research app, not a hosted product.
- No auth, accounts, billing, cloud storage, database, queue, or deployment pipeline in this build.
- Uploads are accepted only to make the product flow tangible; they do not feed real audio/video/text encoders yet.
- Training defaults must be small enough to run on CPU.
- Real Algonauts/CNeuroMod ingestion, real feature extraction, and GPU-scale training require separate PRDs.
- Windows dev commands should use `npm.cmd` because PowerShell blocks `npm.ps1` in this environment.
</proposed_plan>
