# AGENTS.md — rules for any agent working in this repo

This file governs all AI-agent (and human) contributions to **meta-tribe-v2**. Read [README.md](README.md) first, then the current roadmap at [docs/plans/2026-08-01-tribe-v2-functional-brain-mapping-roadmap.md](docs/plans/2026-08-01-tribe-v2-functional-brain-mapping-roadmap.md). Use the older PRD and research documents for historical context, not as proof that their proposed scope has shipped. If a rule here conflicts with a convenient shortcut, the rule wins.

## 0. What you are working on

`meta-tribe-v2` is a local research application for multimodal fMRI encoding and brain-response visualization. Today it contains two connected but incomplete surfaces:

- `src/brainencoder/`: a working NumPy teacher/student baseline over deterministic synthetic text, audio, and video feature tensors. It validates model/data contracts, trains a subject-specific head, and writes local run artifacts.
- `src/app/`: a Next.js dashboard shell for uploads and runs. It expects upload/run APIs and run-detail routes that have not been implemented yet, so this is not currently an end-to-end functional brain-mapping product.

The current product direction is the proposed roadmap in `docs/plans/2026-08-01-tribe-v2-functional-brain-mapping-roadmap.md`: accept a short stimulus, run real TRIBE v2 inference, persist time-by-vertex predictions, and render them on an interactive fsaverage5 cortical surface synchronized to the stimulus. The shortest path uses Meta's official TRIBE v2 model and checkpoint for research use; an independent clean-room model remains a separate, longer research track.

Keep these truths explicit in every change:

- **The current baseline is synthetic.** Uploaded bytes are not interpreted; upload metadata only seeds deterministic placeholder features. Current outputs have no anatomical meaning and are not measured or validated fMRI.
- **The intended product output is a predicted average-subject response.** It is not mind reading, a personal brain scan, a diagnosis, or a clinical system.
- **TRIBE v2 and a clean-room model are different tracks.** Loading Meta's released implementation or weights is not clean-room and is governed by their license. Do not blur the approaches in code, artifacts, or product copy.
- **Local research use comes first.** There is no auth, hosted service, database, queue, billing, or multi-user security boundary today. GPU requirements, gated model access, large downloads, privacy, and licensing must be measured and documented before hosted deployment is proposed.

The near-term delivery order is:

1. Restore the local full-stack shell: upload/run APIs, safe artifact delivery, run detail, structured errors, and browser coverage.
2. Add a separate real TRIBE v2 inference path with explicit hardware, model-access, provenance, and failure contracts.
3. Add fsaverage5 geometry, efficient binary activation transport, and an interactive WebGL cortical renderer.
4. Synchronize stimulus playback, transcript/waveform, prediction time, and the documented HRF offset.
5. Add scientific inspection, exports, provenance, limitations, and license presentation.

## 1. Commits

- **Commit frequently.** One logical change = one commit. A commit should be reviewable in under two minutes.
- **Format:** conventional-commit style, lowercase, imperative:
  - `feat: add pause/resume to the Sandbox interface`
  - `fix: keep the SSE cursor monotonic across reconnects`
  - `refactor: extract the worker claim loop from server.py`
  - `docs: record the microVM vendor decision`
  - `chore: bump playwright`
- The subject line describes **what changed and where**, not "update code" or "wip". Body (optional) explains *why* when it isn't obvious.
- Never batch unrelated changes into one commit. If your diff touches the sandbox and the SSE layer for different reasons, that's two commits.

## 2. Modularity — the core law

- **Production-ready from the outset.** No placeholder functions that "will be filled in later," no `// TODO: handle errors`. If the step ships it, the step ships it whole: typed, error-handled, edge-cased for the PRD's requirements.
- **Extensible, not bespoke.** Never write a function usable only for this one call site. Preserve the existing boundaries: experiment configuration in `src/brainencoder/config.py`, synthetic data contracts in `data.py`, model math in `model.py`, orchestration in `training.py`, artifacts in `artifacts.py`, filesystem safety in `src/lib/localStore.ts`, and run projection in `src/lib/runReader.ts`. New real-inference work gets its own boundary; do not quietly turn the synthetic training modules into wrappers around TRIBE.
- **Build the interface before picking the vendor.** This rule generalises: the abstraction is what keeps the inference service, artifact store, renderer, and deployment choices reversible.
- **Single-purpose modules.** A file does one thing. Route handlers should not implement model inference; model code should not know HTTP; cortical rendering should not parse arbitrary run-directory state.
- Keep heavyweight inference out of a Next.js request lifetime. Python owns event preparation, feature extraction, checkpoint loading, inference, and prediction serialization. Next.js owns local upload/run APIs, safe artifact reads, stimulus presentation, and the browser UI.

## 3. Edits — targeted, never destructive

- **If a single-line edit does it, make a single-line edit. Never delete and rewrite a file when a targeted edit would do.**
- Touch only the files the current step requires. No drive-by refactors, no reformatting untouched code, no "while I'm here" cleanups, no dependency additions the plan didn't call for.
- Scrutinize your own diff before committing: if any changed line isn't required by the current step, revert it.
- **`uploads/` and `runs/` are runtime data** (gitignored). Never hand-edit generated run state to make a check pass, and never commit uploads, checkpoints, predictions, caches, or downloaded model assets.
- **The scientific contract is load-bearing.** Shape order, modality order, timebase, HRF offset, hemisphere/vertex ordering, mesh identity, normalization, checkpoint identity, and stimulus provenance must remain explicit. A “harmless” transpose, reindex, resample, or normalization change can produce plausible-looking but scientifically false output. Changes to these contracts require tests and an artifact/schema note.
- **Do not dress up the synthetic baseline as real inference.** Preserve it as a fast deterministic fixture. Real TRIBE v2 inference and any future original trainable encoder must be named, configured, tested, and reported as distinct backends.

## 4. Planning & execution loop

1. **Research before planning.** Prefer the industry-standard approach; confirm with current primary sources before committing to a plan (official TRIBE v2 code/model card, encoder requirements, fsaverage5 geometry/provenance, binary scientific formats, browser GPU constraints, and relevant licenses). Don't guess at APIs, model shapes, prices, hardware limits, or license terms from memory.
2. **Write the plan first** under `docs/plans/` with a dated descriptive filename, numbered steps, and acceptance criteria per step; commit it before implementing.
3. **Execute step by step. After every step, stop and check:**
   - Production-ready? (`pytest tests/ -q` green, `npm.cmd run typecheck` and `npm.cmd run build` clean, handles the plan's edge cases for that surface)
   - Scope drift? Compare the diff against the plan step. **Do exactly what the plan requires — no more, no less.**
4. **If confused, blocked, or the plan turns out wrong: STOP and ask.** Don't improvise around ambiguity, don't silently substitute your own design decision, don't push through errors with workarounds.
5. Mid-build deviations (step impossible, better standard exists) → stop, propose, wait for a yes, update the plan file in the same commit as the change.
6. Significant architecture choices get a short record under `docs/decisions/NNN-<slug>.md` (context → options → decision → consequences). Don't relitigate accepted choices without new evidence.

## 5. Quality floor (every step's check)

- `pytest tests/ -q`, `npm.cmd run typecheck`, and `npm.cmd run build` must pass before every push. Python commands run with `PYTHONPATH=src` unless the package is installed in the active environment.
- TypeScript strict; no `any` unless the plan explicitly allows it. Python: type hints on every public function, no bare `except`.
- Frontend: no layout break at ≥768px; interactive brain views must have a useful non-WebGL error state and must not make core status/provenance unreadable. Visual work is verified at representative desktop and narrow viewports, with screenshots reviewed before committing. Once browser automation exists, the upload-to-run and visualization happy paths belong in it.
- New dependencies require justification in the plan first. **Default answer to new dependencies is no** — especially for large ML, media, and WebGL packages whose licensing, download size, native requirements, and browser cost have not been checked.
- **No secrets in the repo.** Env vars go in a gitignored local env file, never committed. Hugging Face tokens and other model credentials must never enter run artifacts, logs, uploaded-stimulus directories, browser responses, or downloadable bundles.
- Scientific and product claims are part of the quality floor. Synthetic results must say `data_source: "synthetic"`, `features_source: "synthetic_placeholder"`, and `validated_on_real_fmri: false`. Real inference must record model/checkpoint identity, license, stimulus hash/type/duration, mesh and hemisphere order, vertex counts, timebase, HRF offset, prediction shape, and artifact format.
- Large time-by-vertex predictions are not JSON payloads. Preserve a scientific download format such as compressed NumPy and use a browser-efficient binary float representation for visualization.

### Dev-host quirks (Windows) — do not “fix” these back

- Use `npm.cmd`, not `npm`, in PowerShell automation on machines where the `npm.ps1` execution-policy shim is blocked.
- Set `$env:PYTHONPATH='src'` before invoking `python -m brainencoder.cli ...` from the repository root when the package is not installed.
- The checked-in synthetic fixture is CPU-compatible and must remain usable without network access, external datasets, gated weights, or a GPU.
- All local paths derived from upload IDs, run IDs, or artifact names must resolve through the safety helpers in `src/lib/localStore.ts`; do not replace them with string concatenation.
- Runtime directories and downloaded caches can be large. Keep `uploads/`, `runs/`, model caches, checkpoints, predictions, and browser artifacts out of Git.

## 6. Security and scientific invariants (never regress these)

These are non-negotiable even for a local prototype. A diff that weakens one is wrong even if it passes tests:

1. **Every client-supplied ID and artifact path is validated before filesystem access.** Resolve the final path inside its intended upload/run root; reject traversal and absolute-path escapes.
2. **Uploads are untrusted content.** Validate size and supported type, generate server-owned filenames, never execute uploaded files, and do not serve active content from an unsafe context.
3. **Subprocess inputs are structured and allowlisted.** Do not interpolate upload names, run IDs, config values, or artifact paths into shell command strings.
4. **Secrets never cross into artifacts or the browser.** Model tokens stay in the inference environment and are scrubbed from errors and logs.
5. **An output is not anatomically meaningful without a declared mapping.** Vertex count alone is insufficient; record mesh, hemisphere order, per-hemisphere counts, index order, and provenance, and test them against the renderer.
6. **Predictions are not measurements.** Never present average-subject model output as a user's personal neural activity, thoughts, diagnosis, or treatment information.
7. **Synthetic, official-checkpoint, and clean-room outputs stay distinguishable.** Each run and export records its backend, data source, checkpoint/training provenance, validation status, and license constraints.
8. **Private stimuli require deliberate handling.** A hosted proposal must define retention, deletion, access control, upload limits, logging, and privacy policy before accepting user media; local-only behavior does not solve hosted privacy.

## 7. Priorities when time runs short

For the current roadmap, in order: (1) make the existing local shell truthful and functional—no missing API routes, polling 404s, JSON parse failures, unsafe artifact reads, or dead run-detail links; (2) prove real content-dependent TRIBE v2 predictions with explicit model, hardware, access, license, and provenance contracts; (3) map every value to the correct fsaverage5 vertex and render it efficiently; (4) synchronize the stimulus and prediction timelines with an unambiguous HRF offset; (5) add deeper scientific inspection and exports.

For the research program, protect honesty and reproducibility first. A fast synthetic test is valuable, an official checkpoint demo is valuable, and an original clean-room encoder may become valuable—but they answer different questions. Never sacrifice that distinction for a more impressive screenshot or product claim.
