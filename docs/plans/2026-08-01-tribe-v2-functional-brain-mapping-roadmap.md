# TRIBE v2 Functional Brain-Mapping Audit and Roadmap

**Date:** 2026-08-01  
**Repository:** `ezrazhang7/meta-tribe-v2`  
**Audit target:** commit `7870e92` on `main`  
**Status:** Proposed implementation roadmap

## Executive summary

The repository is not currently a functional brain-mapping application. It contains:

- a working NumPy teacher/student smoke test over synthetic tensors;
- a Next.js dashboard shell that references API and detail routes that do not exist;
- no real stimulus feature extraction;
- no pretrained TRIBE inference;
- no cortical surface representation;
- no on-screen brain visualization.

The shortest honest path to useful brain mapping is to integrate Meta's released TRIBE v2 inference stack and checkpoint, persist its time-by-vertex predictions, and render those predictions on an fsaverage5 cortical mesh in WebGL. Training an independent clean-room model should be treated as a separate research track rather than hidden inside the product MVP.

Meta's current public release is **TRIBE v2**, not TRIBE v3. The official model maps text, audio, and video features onto approximately 20,484 fsaverage5 cortical vertices and returns one predicted response vector per retained time step.

Primary references:

- [Meta announcement](https://ai.meta.com/blog/tribe-v2-brain-predictive-foundation-model/)
- [Official model card](https://huggingface.co/facebook/tribev2)
- [Official implementation](https://github.com/facebookresearch/tribev2)
- [Official visualization notebook](https://github.com/facebookresearch/tribev2/blob/main/tribe_demo.ipynb)

## Audit methodology

The repository was cloned from GitHub and inspected source-by-source. The following checks were run successfully:

```text
npm run typecheck
npm run build
PYTHONPATH=src python -m unittest discover -s tests -v
```

Results:

- TypeScript typecheck passed.
- Next.js production build passed.
- All six Python unit tests passed.
- The build exposed only `/` and `/_not-found`; it exposed no API routes or run-detail page.
- npm reported that the pinned Next.js 14.2.23 release has a known security vulnerability and should be upgraded.

The app was then started locally and inspected with packaged headless Chromium at a 1440×1000 viewport. After the page loaded and polling ran:

```text
canvas elements:       0
SVG elements:          0
images:                0
WebGL contexts:        0
/api/uploads responses: 404
/api/runs responses:    404
```

The rendered UI displayed:

```text
SyntaxError: Unexpected token '<', "<!DOCTYPE "... is not valid JSON
```

That error occurs because the client attempts to parse Next.js's HTML 404 page as JSON.

## Specific findings

### 1. The frontend references nonexistent routes

`src/app/page.tsx` calls:

- `GET /api/uploads`
- `POST /api/uploads`
- `GET /api/runs`
- `POST /api/runs`
- `/runs/:run_id`

No corresponding files exist under `src/app/api/` or `src/app/runs/`. Consequently:

- initial data loading fails;
- polling generates repeated 404s;
- uploads cannot complete;
- runs cannot start;
- the run detail link can never resolve;
- the start button remains disabled in the initial state.

The utilities in `src/lib/localStore.ts`, `configFactory.ts`, and `runReader.ts` appear intended for these routes, but nothing invokes them from an HTTP handler.

### 2. Uploaded content is never encoded

The current product copy accurately admits this, but the distinction is fundamental: an upload's bytes only influence a deterministic seed through `upload_seed()`. The audio, video, image, or language content is not interpreted.

There is no:

- video frame extraction;
- audio extraction or resampling;
- speech transcription;
- word-level timing;
- LLaMA feature extraction;
- V-JEPA2 feature extraction;
- Wav2Vec-BERT feature extraction;
- shared feature cache.

Two different files can only produce different random synthetic fixtures. They do not produce content-dependent brain-response predictions.

### 3. The model is not a Transformer brain encoder

`TemporalFusionTransformer` is a fixed NumPy temporal mixer. It:

- averages the current, previous, and next hidden state;
- multiplies by fixed random matrices;
- applies `tanh`;
- has no attention;
- has no trainable temporal parameters;
- is not saved in the checkpoint.

The modality projectors are also fixed random matrices. The only trainable parameters are the subject-head weight and bias.

The checkpoint therefore contains only:

```text
head_weight
head_bias
```

This is useful for smoke-testing tensor plumbing, but it is not equivalent to TRIBE's learned multimodal Transformer.

### 4. The target is synthetic self-distillation, not fMRI

`make_synthetic_split()` creates random input tensors and asks a randomly initialized teacher model to generate targets. A student model then learns the teacher's subject-specific linear head.

No real BOLD response, cortical surface, voxel, parcel atlas, subject scan, or held-out neuroscience dataset participates in the test. A high Pearson value only demonstrates recovery of the generated synthetic relationship.

### 5. The output has no anatomical meaning

The dashboard allows arbitrary output dimensions from 8 to 512 and labels them “Synthetic output parcels.” There is no mapping from output index to:

- fsaverage5 vertices;
- left/right hemispheres;
- MNI coordinates;
- HCP or Schaefer ROIs;
- cortical faces;
- sulcal background geometry.

Even if the current predictions were rendered, they could not be positioned meaningfully on a brain.

### 6. There is no visualization substrate

The application includes no Three.js, React Three Fiber, WebGL, canvas, SVG, cortical mesh, colormap, shader, timeline, waveform, transcript display, or stimulus player.

The official TRIBE v2 demo synchronizes stimulus frames, audio, language events, and per-second cortical predictions. The present dashboard renders only configuration forms and a run table.

### 7. Tests validate the toy, not the intended product

The Python tests validate configuration, tensor shapes, determinism, HRF index shifting, metrics, and synthetic learning. Those are reasonable unit tests for the current baseline.

Missing test coverage includes:

- upload APIs;
- job creation;
- subprocess/worker behavior;
- status polling;
- artifact serving;
- route traversal protection through HTTP;
- real inference;
- prediction shape and provenance;
- cortical mapping;
- browser rendering;
- synchronized timeline behavior;
- failure and restart paths;
- console/network error assertions.

## Recommended product target

A credible first release should do one thing end-to-end:

> Accept one short video, audio, or text stimulus; run real TRIBE v2 inference; and display the time-varying predicted response on an interactive fsaverage5 cortical surface synchronized to the stimulus.

### Minimum result contract

Each completed prediction should have a manifest similar to:

```json
{
  "run_id": "run_...",
  "status": "completed",
  "model": {
    "id": "facebook/tribev2",
    "checkpoint_sha256": "...",
    "license": "CC-BY-NC-4.0"
  },
  "stimulus": {
    "sha256": "...",
    "type": "video",
    "duration_seconds": 52.21
  },
  "prediction": {
    "mesh": "fsaverage5",
    "hemispheres": ["left", "right"],
    "vertices_per_hemisphere": 10242,
    "total_vertices": 20484,
    "timebase_hz": 1,
    "hrf_offset_seconds": 5,
    "timesteps": 53,
    "artifact": "predictions.f32"
  }
}
```

Predictions should be stored as compressed NumPy for scientific download and as a browser-efficient binary float format for visualization. Large time-by-vertex arrays should not be serialized as JSON.

## Recommended architecture

```mermaid
flowchart TD
    A["Video, audio, or text"] --> B["Upload and event preparation"]
    B --> C["GPU inference worker"]
    C --> D["TRIBE v2 checkpoint"]
    D --> E["Time × 20,484 vertices"]
    E --> F["Artifact store"]
    F --> G["Next.js API"]
    G --> H["WebGL cortical renderer"]
```

### Web application

Keep Next.js for the product UI, but make it responsible for:

- upload creation and validation;
- job submission;
- status and progress reads;
- run manifests;
- safe artifact delivery;
- stimulus playback;
- visualization and scientific inspection.

It should not own heavyweight Python inference as an unmanaged request-lifetime subprocess.

### Python inference service

Use a dedicated Python worker/service for:

- event dataframe construction;
- audio extraction;
- transcription and word timings;
- multimodal feature extraction and caching;
- checkpoint loading;
- GPU inference;
- prediction serialization;
- progress and failure reporting.

For a local-only prototype, a small FastAPI service plus one persistent worker is sufficient. A hosted deployment can later add a queue and GPU worker pool.

### Browser renderer

Use Three.js or React Three Fiber to load the fsaverage5 left/right hemisphere geometry once. For each time step:

1. load or address the corresponding `Float32Array`;
2. normalize using the selected global/percentile scale;
3. upload activation values as a vertex attribute or texture;
4. color the mesh in a shader;
5. retain sulcal shading underneath the activation overlay.

Required controls:

- play/pause;
- timeline scrubbing;
- lateral, medial, dorsal, and ventral views;
- left, right, and both hemispheres;
- orbit/zoom;
- colormap;
- threshold;
- symmetric/asymmetric scale;
- global versus frame normalization;
- five-second HRF-offset explanation.

## Proposed pull-request sequence

### PR 1 — Restore the promised full-stack shell

Implement:

- `GET/POST /api/uploads`;
- `GET/POST /api/runs`;
- `GET /api/runs/:id`;
- safe artifact delivery;
- `/runs/:id` UI;
- structured JSON error responses;
- frontend/API integration tests;
- Playwright smoke coverage;
- upgrade to a supported patched Next.js version.

Acceptance criteria:

- no 404s during normal polling;
- no JSON parse errors;
- an upload creates metadata;
- a run can enter pending/running/completed/failed states;
- refreshing the page preserves the run;
- the browser console remains clean.

### PR 2 — Replace synthetic product inference with real TRIBE v2 inference

Implement a separate Python inference entry point or service around the official `TribeModel`:

```python
model = TribeModel.from_pretrained(
    "facebook/tribev2",
    cache_folder="./cache"
)
events = model.get_events_dataframe(video_path=video_path)
predictions, segments = model.predict(events)
```

Do not expose arbitrary “training epochs” in this flow. Loading a pretrained model and predicting a response is not a user-configurable training job.

Acceptance criteria:

- a documented sample stimulus completes on supported hardware;
- the result shape is `[timesteps, 20484]`;
- predictions are finite and nonconstant;
- rerunning the same input/checkpoint is reproducible within documented tolerances;
- checkpoint, mesh, timebase, and stimulus hashes are recorded;
- failures such as no GPU, gated LLaMA access, unsupported media, or missing encoder assets are explicit.

### PR 3 — Add the cortical data and rendering layer

Implement:

- licensed/provenanced fsaverage5 geometry;
- left/right mesh loading;
- binary activation artifact endpoint;
- WebGL surface renderer;
- activation colormap and legend;
- timestep updates without remounting the scene.

Acceptance criteria:

- every prediction index maps to a documented cortical vertex;
- a 30–60 second result can be scrubbed without repeated full-file downloads;
- activation visibly changes between nonidentical time steps;
- rendering stays responsive on a normal desktop;
- screenshots and automated tests prove that a canvas/WebGL context exists.

### PR 4 — Synchronize stimulus and brain activity

Implement:

- video/audio/text presentation;
- audio waveform;
- timed transcript;
- linked playhead;
- frame/time labels;
- HRF offset indicator;
- empty/audio-only/text-only states.

Acceptance criteria:

- seeking either the stimulus or prediction timeline updates the other;
- the displayed response time and source-stimulus time are unambiguous;
- pause, resume, restart, and end-of-media states work without console errors.

### PR 5 — Add scientific inspection and provenance

Implement:

- vertex and ROI hover/click;
- atlas labels;
- selected ROI/vertex time-series chart;
- normalization and threshold controls;
- GIFTI/NumPy/CSV export where appropriate;
- model card, limitation, and license display;
- complete run provenance.

Acceptance criteria:

- a selected vertex reports hemisphere, vertex index, activation, and time;
- ROI aggregation is deterministic and tested;
- exports round-trip to the stored predictions;
- the UI never presents predicted average-subject activity as a personal diagnosis or literal mind reading.

## Clean-room research track

The existing NumPy prototype should remain available as a small fixture or be moved under an explicitly synthetic namespace. It should not be incrementally dressed up as a real model.

If the project requires commercial use or independence from Meta's CC BY-NC release, create a separate research program with:

- licensed real fMRI datasets;
- BIDS/fMRIPrep-compatible manifests;
- frozen multimodal encoders with reviewed licenses;
- original PyTorch attention model;
- real surface/parcellation targets;
- training and validation splits by stimulus family;
- ridge/linear baselines;
- modality ablations;
- per-subject, per-ROI, and per-vertex Pearson metrics;
- independent scientific validation.

This is a multi-month research and infrastructure effort, not an extra frontend milestone.

## Key decisions and recommended defaults

| Decision | Recommended default | Reason |
|---|---|---|
| Immediate model | Official TRIBE v2 checkpoint | Fastest route to actual content-dependent cortical predictions |
| Product claim | “Predicted average-subject fMRI response” | Accurate and materially less misleading than “brain simulation” |
| Deployment | Local research prototype first | Model assets, GPU memory, latency, and licensing need measurement |
| Initial input | Short video first | Exercises all three modalities and matches the official demo |
| Visualization | Interactive fsaverage5 cortical surface | Matches the checkpoint's anatomical output contract |
| Artifact transport | Binary float chunks plus downloadable NumPy | Efficient in-browser and scientifically reusable |
| Synthetic pipeline | Preserve as a fixture only | Useful for tests, inappropriate for product results |
| Commercial path | Separate clean-room program | Official code and weights are CC BY-NC |

## Risks

### Licensing

Meta's released code and weights are CC BY-NC 4.0. A checkpoint-powered release must remain within that license. “Clean-room architecture” documentation does not make a product clean-room if it directly loads Meta's implementation or weights.

### Compute and model access

The official pipeline requires large multimodal encoders, including gated LLaMA access, significant downloads, a persistent cache, and realistically a GPU. Installation, cold-start time, memory, and prediction latency must be measured before selecting hosting.

### Privacy

Uploaded stimuli may contain private speech, faces, or copyrighted media. Local-only operation is the safest first deployment. Hosted operation requires retention controls, deletion, upload limits, and a clear privacy policy.

### Scientific interpretation

TRIBE v2 is a stimulus-to-response encoding model. It does not read a user's thoughts. Its released checkpoint predicts an average-subject cortical response and is not a clinical or diagnostic system.

### Frontend performance

A minute of predictions contains roughly 1.23 million values. Binary transport and GPU-side coloring are straightforward, but naïve JSON, React state copies, or per-frame geometry reconstruction will cause unnecessary latency and memory pressure.

## Definition of project-level success

The project can claim functional brain mapping only when all of the following are true:

1. A real stimulus is processed by real multimodal encoders.
2. A trained checkpoint produces content-dependent cortical predictions.
3. Every output value maps to a known anatomical vertex or parcel.
4. The browser renders those predictions on the matching cortical surface.
5. The visualization is synchronized to stimulus time.
6. The run records checkpoint, mesh, timebase, normalization, and input provenance.
7. Automated browser tests verify the upload-to-visualization path with no console or network errors.
8. Product copy clearly distinguishes predicted fMRI response from mind reading, diagnosis, and measured personal brain activity.
