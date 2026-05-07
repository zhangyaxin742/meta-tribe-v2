# Technical Research Report: TRIBE v2 Brain-Model Clone

**Date:** 2026-05-07  
**Author:** Codex  
**Decision status:** Draft  
**Implementation decision:** Prototype first

## BLUF

Build a bounded research prototype around Meta's official TRIBE v2 release before attempting any independent clone. TRIBE v2 is not a general artificial brain or mind-reading system; it is a multimodal brain-encoding model that predicts fMRI-style brain responses to video, audio, and language stimuli. The fastest safe path is to wrap the official non-commercial model for local inference, add a small demo/evaluation harness, and defer any commercial product or from-scratch training until licensing, data rights, compute, and clinical/ethics claims are resolved.

## Recommendation

- **Recommended path:** Prototype a "TRIBE-like brain response sandbox" using Meta's public `facebookresearch/tribev2` code and `facebook/tribev2` weights, with clear non-commercial/research labeling.
- **Why this path:** Meta has already released code, weights, demo, and paper. Reproducing the model from scratch would require large fMRI datasets, GPU training infrastructure, and neuroscience evaluation expertise. A wrapper prototype gives us learning value quickly without pretending we can recreate the research system from an empty repo.
- **What not to do:** Do not market this as a commercial clone, human digital twin, diagnostic tool, persuasion engine, or mind-reading product. Do not train on private neural/medical data without consent, IRB/legal review, and privacy controls.

## User goal

Create a system inspired by Meta's TRIBE v2: a "brain" model that accepts multimodal stimuli and predicts human brain-response patterns, eventually as a foundation for experiments, visualization, and possibly higher-level AI behavior research.

## Existing repo constraints

- **Stack:** None yet. The repo only contains `README.md`, `.gitignore`, and local agent skills.
- **Relevant files:** `README.md`; this report at `docs/technical-research/2026-05-07-tribe-v2-brain-clone.md`.
- **Existing patterns:** No app, package manager, tests, model-serving code, data layer, or auth exists.
- **Existing dependencies to reuse:** None in the repo.
- **Constraints:** New architecture must be selected from scratch. The project name and README suggest cloning Meta TRIBE v2, but the safe interpretation is a research prototype or compatibility wrapper, not unauthorized commercial reuse.

## Current External Research

### Industry/incumbent pattern

Production neuroAI systems separate four concerns: stimulus preprocessing, pretrained modality encoders, temporal fusion/alignment, and brain-space prediction/evaluation. TRIBE v2 follows that pattern: video/audio/text inputs are embedded by existing modality models, fused through a Transformer-style architecture, then mapped to cortical response predictions.

The practical MVP should use this same separation. It lets us swap encoders, cache embeddings, evaluate predictions, and avoid entangling UI, model inference, and experiment metadata.

### APIs / SDKs / vendors

| Area | Finding | Source | Impact |
|---|---|---|---|
| API availability | Meta released a TRIBE v2 blog, model, codebase, paper, and interactive demo. | Meta AI blog, accessed 2026-05-07 | We should start from official release artifacts instead of reverse engineering from articles. |
| Model purpose | TRIBE v2 predicts high-resolution fMRI brain activity for sights, sounds, and language, including zero-shot predictions for new subjects, languages, and tasks. | Meta AI blog and paper page, accessed 2026-05-07 | Product language must stay precise: fMRI response prediction, not consciousness or hidden-thought decoding. |
| Training data | Meta's paper page says the unified dataset contains over 1,000 hours of fMRI across 720 subjects. | Meta AI paper page, accessed 2026-05-07 | Training a real clone from scratch is not an MVP unless we can license comparable data and compute. |
| SDK/package | Official GitHub package is Python, installable with `pip install -e .`; `pyproject.toml` requires Python `>=3.11` and Torch `>=2.5.1,<2.7`. | GitHub repo and `pyproject.toml`, accessed 2026-05-07 | MVP should use a Python service or notebook first, not force this directly into a JS app. |
| Encoders | Hugging Face model card lists LLaMA 3.2 for text, V-JEPA2 for video, and Wav2Vec-BERT for audio. | Hugging Face model card, accessed 2026-05-07 | Dependencies are heavyweight and may require gated model access; build an offline/local-first prototype. |
| Output | Hugging Face states predictions are for the "average" subject and live on the fsaverage5 cortical mesh, about 20k vertices. | Hugging Face model card, accessed 2026-05-07 | Initial UX should visualize average-subject cortical activity, not personalized brains. |
| Auth/secrets | Hugging Face model card says the text encoder requires access to the gated LLaMA 3.2-3B model and a Hugging Face read token. | Hugging Face model card, accessed 2026-05-07 | Add `.env.example` later with `HF_TOKEN` only; never commit tokens. |
| Hosting | Hugging Face says the model is not deployed by an Inference Provider. | Hugging Face model card, accessed 2026-05-07 | Expect self-hosted inference; browser-only MVP is unrealistic. |
| License | Meta/Hugging Face list TRIBE v2 as CC BY-NC 4.0. | Meta AI blog, GitHub, Hugging Face, accessed 2026-05-07 | Non-commercial only unless Meta grants separate commercial rights. |
| Safety/compliance | The system models neural response patterns and could be misrepresented as medical/neural profiling. | Inference from model purpose and license constraints | Any demo must include consent, no-diagnosis disclaimers, no individual profiling, and audit logs if user media is stored. |

## Assumptions Checked

| Assumption | Verified? | Evidence | Consequence if wrong |
|---|---:|---|---|
| TRIBE v2 is publicly available. | Yes | Official Meta blog links to model, code, paper, and demo. | If access changes, prototype must use cached/forked code or stop. |
| It is safe to use commercially. | No | Official release is CC BY-NC 4.0. | Commercial use requires new licensing or an independently trained/reimplemented system. |
| It is a general "brain" or mind clone. | No | Official sources describe fMRI response prediction to stimuli. | Product positioning must be corrected to avoid misleading claims. |
| The repo already has app infrastructure. | No | Local inspection found no package/app code. | First implementation must scaffold a minimal Python project or notebook harness. |
| From-scratch training is a small MVP. | No | Official paper data scale is over 1,000 fMRI hours across 720 subjects. | Start with inference/wrapper prototype. |

## MVP Scope

### In Scope

- Research-only local inference using official TRIBE v2 code/weights.
- Input adapters for one local video, audio, or text file.
- Prediction cache keyed by input hash and model version.
- Basic cortical-response output serialization, for example `.npz` plus metadata `.json`.
- One visualization path: notebook or static image export.
- A short README that states non-commercial use, model source, license, and limitations.

### Out of Scope / Non-Goals

- Commercial deployment using Meta weights.
- Training a full TRIBE v2 clone from scratch.
- Personalized neural predictions for identified users.
- Diagnosis, treatment, mental-health scoring, cognitive-load scoring, hiring, advertising targeting, or manipulation claims.
- Real-time streaming inference.
- Uploading user media to third-party services without consent.

## Architecture Plan

### Proposed Flow

1. User provides a local stimulus file: video, audio, or text.
2. Inference CLI validates file type, size, consent flags, and local output path.
3. TRIBE v2 adapter loads official `TribeModel.from_pretrained("facebook/tribev2")`.
4. Adapter creates the events dataframe via `get_events_dataframe(...)`.
5. Adapter runs `predict(events=df)`.
6. Results are saved with input hash, timestamps, model id/version, license notice, and output shape.
7. Visualization module renders a notebook/static cortical map for inspection.

### Data Model / Schema Changes

For prototype files, use local artifacts rather than a database:

```text
runs/
  <run_id>/
    input-metadata.json
    events.parquet
    predictions.npz
    segments.json
    preview.png
```

Future database schema, only if a web app is added:

- `stimuli`: id, owner_id, media_type, file_hash, storage_uri, duration_ms, consent_status, created_at.
- `model_runs`: id, stimulus_id, model_name, model_version, status, started_at, completed_at, error_code.
- `prediction_artifacts`: id, run_id, artifact_type, storage_uri, shape, checksum.

### API Routes / Functions / Services

Prototype first:

- `scripts/run_tribe_inference.py`: local CLI entry point.
- `src/meta_tribe/tribe_adapter.py`: official TRIBE v2 wrapper.
- `src/meta_tribe/artifacts.py`: hash, metadata, cache, artifact writes.
- `notebooks/tribe_v2_demo.ipynb`: repeatable demo and visualization.

If web UI is later required:

- `POST /api/stimuli`: create upload record.
- `POST /api/model-runs`: enqueue run.
- `GET /api/model-runs/:id`: status and artifact links.

### Webhooks / Background Jobs

- No external webhooks for MVP.
- If web UI exists later, inference should run as a background job because model loading and media preprocessing can be slow.
- Idempotency key: `sha256(input_file) + model_version + run_config`.
- Retry only preprocessing/transient model-load errors; do not retry unsupported media or missing model access.

### Environment Variables / Secrets

```text
HF_TOKEN=<Hugging Face read token for gated model access; never commit>
TRIBE_CACHE_DIR=<local model/cache directory>
TRIBE_RUNS_DIR=<local output directory for predictions>
```

## Implementation Plan

1. Scaffold a Python 3.11 project with `src/`, `scripts/`, `notebooks/`, and tests.
2. Add dependency documentation for installing official TRIBE v2 from GitHub in a virtual environment.
3. Add `.env.example` with `HF_TOKEN`, cache directory, and output directory placeholders.
4. Build local CLI around `TribeModel.from_pretrained(...)`, with strict file validation and metadata output.
5. Add a tiny smoke test that mocks the TRIBE adapter rather than downloading model weights in CI.
6. Add README language that distinguishes "TRIBE v2 research wrapper" from "independent commercial clone."
7. Only after the wrapper works, decide whether to build a web UI, cloud queue, or independent non-Meta model.

## Validation Plan

- **Unit tests:** Hashing/idempotency, metadata serialization, media validation, missing-token error handling.
- **Integration/manual tests:** One local text file and one short video/audio file through official TRIBE v2 on a GPU-capable machine.
- **Type/lint/build:** Python tests with `pytest`; optional `ruff`/`mypy` once scaffolding exists.
- **Model/API testing:** Confirm `TribeModel.from_pretrained("facebook/tribev2")` loads after Hugging Face authentication.
- **Failure cases:** Missing `HF_TOKEN`, missing gated LLaMA access, unsupported codec, oversized input, CPU-only runtime, disk-full cache.

## Risk Register

| Risk | Severity | Mitigation | Owner |
|---|---|---|---|
| Non-commercial license blocks product use. | High | Treat as research prototype; seek Meta license or build independent model later. | Founder/legal |
| Misleading "brain clone" claims. | High | Use precise copy: predicts average fMRI response patterns to known stimuli. | Product/engineering |
| Compute/runtime is too heavy for local machines. | Medium | Prototype with short media, caching, and GPU requirement docs. | Engineering |
| Gated LLaMA access blocks setup. | Medium | Document Hugging Face auth; support video/audio-only paths if possible. | Engineering |
| User media privacy. | High | Local-first prototype; do not upload/store media by default; add retention controls before web app. | Engineering |
| Clinical/medical misuse. | High | No diagnosis/treatment claims; add disclaimers; require review before health use. | Founder/legal |
| From-scratch data gap. | High | Avoid training until datasets, consent, and evaluation plan exist. | Research |

## Open Questions

- Is the intended use research/non-commercial, or do we need a commercial product path?
- Do we need to clone Meta's exact released TRIBE v2 behavior, or build a TRIBE-inspired "brain response" architecture with different licensing?
- What hardware is available locally or in cloud: GPU type, VRAM, storage, and allowed budget?
- Should the first deliverable be a CLI/notebook, a web app, or a paper-reproduction benchmark?
- Are we handling user-uploaded media or only repo-owned sample assets?

## Sources

- Meta AI, "Introducing TRIBE v2: A Predictive Foundation Model Trained to Understand How the Human Brain Processes Complex Stimuli", https://ai.meta.com/blog/tribe-v2-brain-predictive-foundation-model/, accessed 2026-05-07. Supports public release, goals, licensing, and high-level capabilities.
- Meta AI Research, "A foundation model of vision, audition, and language for in-silico neuroscience", https://ai.meta.com/research/publications/a-foundation-model-of-vision-audition-and-language-for-in-silico-neuroscience/, accessed 2026-05-07. Supports model scope, fMRI dataset scale, and research claims.
- facebookresearch/tribev2 GitHub repository, https://github.com/facebookresearch/tribev2, accessed 2026-05-07. Supports code availability, installation path, project structure, and license.
- facebook/tribev2 Hugging Face model card, https://huggingface.co/facebook/tribev2, accessed 2026-05-07. Supports pretrained model usage, feature extractors, average-subject output, Hugging Face auth, hosting status, and license.
- facebookresearch/tribev2 `pyproject.toml`, https://github.com/facebookresearch/tribev2/blob/main/pyproject.toml, accessed 2026-05-07. Supports Python and dependency constraints.
