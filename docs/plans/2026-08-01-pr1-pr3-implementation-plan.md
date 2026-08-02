# PR 1–3 Functional Brain-Mapping Implementation Plan

**Date:** 2026-08-01  
**Status:** In progress  
**Roadmap:** `docs/plans/2026-08-01-tribe-v2-functional-brain-mapping-roadmap.md`

## Objective

Complete the first three roadmap pull requests without blurring the existing synthetic
fixture, Meta's official TRIBE v2 checkpoint path, or a future clean-room model:

1. finish and harden the local upload-to-run shell;
2. add a separate, worker-owned official TRIBE v2 inference path and scientific artifact
   contract;
3. transport time-by-vertex predictions efficiently and render them on the matching
   fsaverage5 cortical surface.

PR 4 stimulus synchronization and PR 5 scientific inspection remain out of scope for
this implementation sequence.

## Primary-source findings and dependency decisions

- Meta's official `TribeModel` accepts exactly one text, audio, or video path, prepares an
  events dataframe, and returns `(predictions, segments)`. The official demo reports
  predictions shaped `[timesteps, 20484]`, with one prediction per second.
- Published predictions represent an average subject on fsaverage5. The documented
  hemodynamic offset is five seconds into the past. Left then right hemisphere ordering,
  with 10,242 vertices per hemisphere, will be treated as a required artifact invariant
  and verified against the official output/config before a real run is accepted.
- Meta's implementation and checkpoint are CC BY-NC 4.0. Official-checkpoint runs and
  their UI must display that non-commercial license and attribution; they must never be
  labeled clean-room.
- The official package has a large Python dependency graph (`torch`, multimodal feature
  extractors, media/transcription tooling, and gated model access). It will be installed
  into a dedicated inference environment, not added to the CPU-compatible synthetic
  package dependencies.
- Three.js is the only new browser runtime dependency planned for PR 3. Its indexed
  `BufferGeometry`, typed `BufferAttribute`, and WebGL 2 renderer directly match the
  static-mesh/dynamic-vertex-color workload without adding a React renderer abstraction.
- Mesh assets will be generated from a pinned fsaverage5 source, converted once to
  browser-native typed binary buffers, checked by hash, and accompanied by provenance.
  No downloaded runtime cache or unverified mesh will be committed.

## Measured host constraints

The current Windows host has Python 3.14.5 and NumPy, but no PyTorch, `tribev2`, Nilearn,
Nibabel, NVIDIA driver/GPU, or Hugging Face token. Therefore:

- synthetic tests and browser work must remain offline and CPU-compatible;
- readiness diagnostics and adapter tests can be completed locally with controlled fakes;
- a real official-checkpoint sample cannot satisfy its acceptance gate on this host;
- PR 2 must remain explicitly unvalidated until run in a documented Python 3.11/3.12
  CUDA environment with model access. PR 3 may use a clearly labeled deterministic
  visualization fixture for browser tests, but that fixture is not evidence of real
  inference.

## Step 1 — Commit the implementation plan

Commit this plan before modifying implementation. Do not include pre-existing application
changes in the planning commit.

### Acceptance criteria

- The plan is committed independently.
- Git status still exposes all pre-existing PR 1 work.

## Step 2 — Finish and harden PR 1 filesystem/API foundations

1. Anchor runtime ignore rules to repository-root `/runs/` and `/uploads/` so source route
   directories are tracked.
2. Replace dynamic root tracing with statically scoped runtime-directory resolution that
   remains overridable only by validated server-side test configuration.
3. Keep client responses on a public error-code/message allowlist. Log sanitized internal
   failures server-side without returning paths, commands, environment values, or stack
   details.
4. Validate run overrides as typed bounded integers instead of silently coercing arbitrary
   values.
5. Preserve structured, non-shell subprocess arguments and atomic job-state writes.

### Acceptance criteria

- All route and run-detail files appear in `git status` and can be staged normally.
- Traversal/absolute identifiers fail before filesystem access.
- Expected client errors are structured; unexpected errors use a generic public message.
- `npm.cmd run build` has no whole-project trace warning.
- Python tests, typecheck, and build pass.

## Step 3 — Complete PR 1 browser and failure-state coverage

1. Make the synthetic launcher injectable in tests through server-only, allowlisted
   configuration so Playwright can deterministically hold and fail a job without shell
   interpolation.
2. Test observable pending/running/completed/failed states and page-refresh persistence.
3. Test missing resources, malformed requests, unsupported/oversize uploads, and artifact
   traversal with structured JSON assertions.
4. Capture and inspect successful desktop and narrow-viewport screenshots. Assert no page
   errors, console errors, or unexpected failed normal-path requests.

### Acceptance criteria

- The upload-to-completed-run path survives reload and remains downloadable.
- A deterministic failed run displays a stable failure reason after reload.
- Pending/running transitions are observed without timing races.
- Desktop and narrow screenshots show no clipping at widths of 1440 and 768 pixels.
- `pytest tests/ -q`, `npm.cmd run typecheck`, `npm.cmd run build`, and Playwright pass.
- PR 1 changes are split into reviewable conventional commits.

## Step 4 — Define the PR 2 inference and artifact contracts

1. Add a backend-neutral inference request, readiness result, progress event, and completed
   manifest schema under a new Python inference boundary.
2. Make backend, data/features source, checkpoint/training provenance, validation status,
   license, stimulus SHA-256/type/duration, mesh identity/provenance, hemisphere/index
   order, vertex counts, timebase, HRF offset, prediction shape/dtype/format, and artifact
   hashes mandatory.
3. Serialize scientific predictions as compressed NumPy and browser predictions as
   little-endian float32, never JSON.
4. Validate exact shape `[T, 20484]`, finite values, nonconstant output, exact byte size,
   and left/right ordering metadata before publishing a completed run atomically.

### Acceptance criteria

- Schema round-trips and rejects missing or contradictory scientific fields.
- Serializer tests cover hashes, byte order, shape, NaN/Inf, constant output, and corrupt
  byte lengths.
- The existing synthetic summary remains explicitly synthetic and cannot satisfy the
  official-checkpoint manifest schema accidentally.
- Python tests pass without TRIBE, network access, or GPU.

## Step 5 — Add the official TRIBE v2 adapter and persistent local worker

1. Add a lazy-import official adapter around `TribeModel.from_pretrained`,
   `get_events_dataframe`, and `predict`; never import it in the synthetic path.
2. Resolve and hash `config.yaml` and `best.ckpt`, record immutable Hugging Face revision
   where available, scrub credentials from all errors, and validate supported media.
3. Add a file-backed local queue with atomic claim/recovery semantics and one persistent
   Python worker. Next.js creates requests and reads status; it does not own heavyweight
   inference in a request-lifetime process.
4. Add readiness diagnostics for compatible Python, package import, CUDA/device, model
   access, encoder assets, cache writability, and license acknowledgement.
5. Add an explicit backend selector to the web flow. Official inference exposes no epochs,
   hidden dimension, or training controls.

### Acceptance criteria

- Adapter/worker contract tests pass with a fake official module and real filesystem state.
- Missing package, unsupported Python/device/media, missing access, and corrupt checkpoint
  failures are explicit and sanitized.
- A worker restart recovers queued work and does not double-claim a run.
- A same-input/same-checkpoint fake integration run is deterministic.
- **External gate:** a documented short stimulus completes on supported CUDA hardware with
  real finite, nonconstant `[T, 20484]` output and recorded hashes. This gate is blocked on
  the currently measured host and must not be reported as passed here.

## Step 6 — Add pinned fsaverage5 geometry and binary delivery

1. Add a reproducible conversion script for the pinned left/right inflated surfaces and
   sulcal values. The script validates 10,242 vertices per hemisphere, face bounds,
   coordinate finiteness, ordering, and source hashes before writing typed binary assets.
2. Add a geometry manifest with source URL/version, license/attribution, hashes, dtype,
   byte order, mesh identity, hemisphere order, vertex counts, and face counts.
3. Add allowlisted HTTP Range delivery for prediction `.f32` and static mesh buffers with
   `nosniff`, immutable caching only for content-hashed mesh assets, and no arbitrary paths.
4. Unit-test byte ranges, invalid ranges, exact timestep offsets, and cross-hemisphere
   index mapping.

### Acceptance criteria

- Every activation index has one documented fsaverage5 vertex.
- Asset hashes and sizes are deterministic and validated before rendering.
- A timestep can be fetched by byte range without downloading the full prediction file.
- Invalid/cross-file ranges and paths fail safely.

## Step 7 — Implement and verify the PR 3 WebGL renderer

1. Build a client-only Three.js renderer that loads each mesh once, maintains one dynamic
   activation/color buffer per hemisphere, and updates timesteps without remounting.
2. Provide play/pause, scrubber, hemisphere selection, orbit/zoom, canonical views,
   colormap legend, threshold, and global/frame scaling required by PR 3.
3. Preserve sulcal context under the overlay and show a useful non-WebGL state without
   hiding status, provenance, or scientific limitations.
4. Test with a deterministic, anatomically indexed visualization fixture clearly marked
   synthetic; separately test the real-manifest reader contract.
5. Capture desktop and narrow screenshots and assert canvas/WebGL presence, timestep
   changes, one prediction download with subsequent range reads, responsiveness, clean
   console, and renderer disposal.

### Acceptance criteria

- Nonidentical timesteps visibly change the same mesh without scene remount.
- A 30–60 timestep fixture scrubs responsively with bounded network transfer.
- Canvas/WebGL exists in supported Chromium; the fallback is useful when WebGL is denied.
- Product copy says predicted average-subject response and never measurement, diagnosis,
  personal scan, or mind reading.
- Python tests, typecheck, production build, and all browser tests pass.
- PR 3 changes are split into reviewable conventional commits.

## Deviations recorded during implementation

Logged as required by the last stop condition below.

1. **Step 5.3, queue claim protocol.** The planned rename-based claim - unique
   destination per worker, source name as the lock - is not sound on Windows.
   Two concurrent `os.rename` calls from the same source both returned success,
   and a 24-entry queue drained by 6 threads produced 65 claims. The mutex is
   now `os.open(..., O_CREAT | O_EXCL)` on a per-run claim file, which is
   atomic on both platforms. See `docs/decisions/001-file-backed-inference-queue.md`.

2. **Step 2.2, runtime directory resolution.** No `ROOT_DIR` environment
   override was added. The e2e harness already sets `cwd`, so it bought
   nothing, and an env-controlled filesystem root feeding the artifact route is
   a larger surface than the problem. Overridability lives on the launcher
   instead. The whole-project trace warning was fixed by joining
   `process.cwd()` to a literal subfolder in one expression plus
   `outputFileTracingRoot`; the pre-existing `turbopackIgnore` pragmas were
   inert, since that pragma applies to dynamic `import()`.

3. **Step 2.5, "preserve atomic job-state writes".** They were neither
   concurrency-safe nor monotonic, so this became a fix rather than a
   preservation. See the c6 commit message.

4. **Step 3.2, observable pending.** Not achievable with an in-request spawn,
   so the spawn is deferred to `setImmediate` and the route returns
   `pending`. This also prefigures the PR 2 queue.

5. **Step 4.3 / artifact naming.** `checkpoints/final.pt` remains an
   uncompressed npz under a `.pt` name in the synthetic pipeline. Not renamed:
   it is fixture output, and the compressed-npz requirement is satisfied by
   `tribe_inference.serialization` for the artifacts that matter.

6. **Step 7.4, fixture labelling.** Added `visualization_fixture` as a third
   backend value rather than overloading `synthetic`, so nothing downstream can
   confuse a rendering fixture with model output.

7. **Step 2.3, artifact exposure.** Extended beyond error messages: the
   artifact route served any file under a run directory, so `launch-config.json`
   and `stderr.log` leaked host paths and tracebacks. Now allowlisted.

## Stop conditions

- Stop before claiming PR 2 complete if the external real-model gate has not passed.
- Stop if official output ordering cannot be proven from the checkpoint/config and official
  implementation; vertex count alone is insufficient.
- Stop before committing mesh assets if their source/license/provenance or exact ordering
  cannot be established.
- Any contract deviation requires updating this plan in the same commit as the deviation.
