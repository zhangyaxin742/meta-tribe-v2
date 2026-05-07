# Technical Research Report: Clean-Room TRIBE-Like Architecture

**Date:** 2026-05-07  
**Author:** Codex  
**Decision status:** Draft  
**Implementation decision:** Prototype first

## BLUF

We can build a TRIBE-like model from scratch in the practical sense: no TRIBE runtime wrapper, no TRIBE weights, and original code. The closest viable architecture is not mysterious: frozen multimodal encoders produce time-aligned text/audio/video features, a learned Transformer fusion trunk integrates them over time, and subject-aware regression heads predict fMRI responses on a cortical surface or parcel space. The blocker is not architecture; it is curated fMRI data, licensing, preprocessing, stimulus alignment, compute, and scientific validation. Start with an Algonauts/CNeuroMod-scale benchmark and predict 1,000 parcels before attempting TRIBE v2-scale fsaverage5 or whole-brain outputs.

## Recommendation

- **Recommended path:** Build `BrainEncoder-0`, an independent TRIBE-inspired model trained on public fMRI datasets, beginning with Algonauts 2025/CNeuroMod data and a small prediction target.
- **Why this path:** It avoids Meta TRIBE weights and wrapper dependency while keeping the proven shape: pretrained stimulus encoders plus a learned brain-mapping model.
- **What not to do:** Do not attempt to train all visual/audio/language encoders from raw media and fMRI. Public fMRI data is far too small for that. Do not claim a "brain clone"; claim stimulus-to-fMRI response prediction.

## User goal

Create an independent model close to TRIBE v2 by reading medical/neuroscience papers, using public neuroimaging datasets, and implementing our own architecture rather than wrapping Meta's released model.

## Existing repo constraints

- **Stack:** None. The repo has no app, package manager, model code, tests, training scripts, or dataset tooling.
- **Relevant files:** `README.md`; prior report `docs/technical-research/2026-05-07-tribe-v2-brain-clone.md`; this new report.
- **Existing patterns:** No local patterns for Python packaging, data ingestion, training, checkpoints, experiment config, or evaluation.
- **Existing dependencies to reuse:** None.
- **Constraint:** Any implementation must first scaffold a Python ML project and should be treated as a research prototype, not a production or medical product.

## Current External Research

### Publicly inferable TRIBE v2 architecture

The public TRIBE release describes and exposes enough implementation detail to infer the model family:

1. **Stimulus event layer:** Inputs are represented as events with type, file path/text, start, duration, timeline, and subject metadata.
2. **Feature extraction layer:** Text, video, and audio are converted into dense, time-indexed embeddings with pretrained encoders.
3. **Layer aggregation:** Features can preserve multiple encoder layers and aggregate them by concatenation or averaging.
4. **Modality projectors:** Each modality is projected through an MLP into a shared hidden width.
5. **Fusion:** Projected modality streams are concatenated, summed, or stacked. The release defaults favor concatenation.
6. **Temporal integration:** A Transformer encoder with learned time positional embeddings integrates cross-modal context over time.
7. **Brain mapping head:** A subject-aware output layer maps hidden states to cortical vertices or other fMRI targets.
8. **Hemodynamic alignment:** Targets are shifted by about 5 seconds to compensate for fMRI hemodynamic lag.
9. **Output pooling:** Predictions are pooled to the target fMRI time grid.
10. **Evaluation:** Pearson correlation over vertices/parcels and subjects is the core metric.

### Concrete TRIBE v2 release details to mirror conceptually

| Area | Observed TRIBE v2 detail | Impact for our clean-room model |
|---|---|---|
| Modalities | Video, audio, language. | Build exactly these three first; images can be represented as degenerate short videos later. |
| Encoders | Hugging Face model card names LLaMA 3.2 for text, V-JEPA2 for video, and Wav2Vec-BERT for audio. | We can use non-TRIBE pretrained encoders; choose licenses deliberately. |
| Feature rate | Release defaults extract text/audio/video features at 2 Hz. | Store features in a common timebase, then pool/align to fMRI TR. |
| fMRI target rate | Release defaults configure fMRI at 1 Hz with a 5 second offset. | Initial MVP should model HRF lag explicitly instead of relying on the Transformer to discover it. |
| Output space | Hugging Face says pretrained predictions are average-subject fsaverage5 cortical mesh, about 20k vertices. | MVP should start with Algonauts 1,000 parcels, then move to fsaverage5. |
| Fusion hidden size | Release default config shows `hidden: 1152`, `encoder.depth: 8`, and `low_rank_head: 2048`. | These are reasonable scale targets after a small baseline works; start smaller to prove the pipeline. |
| Model internals | Public code defines modality projectors, optional combiner, Transformer encoder, time position embeddings, optional subject embedding, modality dropout, temporal dropout, optional low-rank head, and subject layers. | Implement the same design pattern in original code, not a line-by-line port. |
| Training | Release defaults show MSE loss, Adam at `1e-4`, OneCycleLR, 15 epochs, batch size 8, Pearson metrics, Slurm-oriented cached feature extraction, and 128 GB memory. | This is a useful scale signal; our first local prototype should use smaller batches and mocked/small data. |
| Data scale | Meta paper page reports over 1,000 hours of fMRI across 720 subjects. | We cannot get TRIBE-quality from papers alone; we need actual licensed fMRI data. |
| License | TRIBE v2 code/weights are CC BY-NC 4.0. | Do not reuse weights/code for commercial product; clean-room implementation still needs dataset and encoder license checks. |

## Proposed Clean-Room Architecture

### Model name

`BrainEncoder-0`: independent multimodal fMRI encoding model.

### Input tensors

Use a common in-memory shape per modality:

```text
text_features:  [B, L_text,  D_text,  T]
audio_features: [B, L_audio, D_audio, T]
video_features: [B, L_video, D_video, T]
target_fmri:    [B, O, T_target]
subject_id:     [B]
```

Where:

- `B` = batch size.
- `L_*` = selected representation layers from each frozen encoder.
- `D_*` = encoder-specific feature width.
- `T` = common stimulus feature timeline.
- `O` = output parcels, vertices, or voxels.

### Core network

```text
for each modality:
  layer_aggregate([B, L, D, T]) -> [B, T, L*D] or [B, T, D]
  modality_projector(MLP + LayerNorm + GELU) -> [B, T, H/3]

fusion:
  concat(text, audio, video) -> [B, T, H]
  add learned time position embedding
  optional modality dropout during training
  TransformerEncoder(depth=N, width=H) -> [B, T, H]

brain head:
  optional low_rank projection -> [B, T, R]
  subject-aware linear head -> [B, T, O]
  transpose/pool to fMRI TR grid -> [B, O, T_target]
```

### Recommended MVP sizes

Start smaller than TRIBE:

```text
H=384 or 768
Transformer depth=4
output=1,000 Algonauts parcels
segment length=30-60 seconds
batch size=1-8 depending on GPU memory
loss=MSE plus Pearson validation
```

Then scale toward:

```text
H=1152
Transformer depth=8
low_rank_head=2048
output=20,484 fsaverage5 cortical vertices
segment length=100 seconds
```

## From-Scratch Boundary

This is the practical clean-room line:

- **Allowed:** Read papers, use public benchmark specs, implement original PyTorch modules, use public non-TRIBE datasets, use public pretrained encoders after license review.
- **Avoid:** Importing `tribev2`, loading `facebook/tribev2` weights, copying Meta source files, or mirroring private training data.
- **Important legal nuance:** I inspected public TRIBE code to produce this report. If strict legal clean-room separation is required, a different implementation engineer should code only from this report and papers, not from Meta source.

## MVP Scope

### In Scope

- Python 3.11+ research project scaffold.
- BIDS/fMRIPrep-compatible dataset ingestion plan.
- One dataset first: Algonauts 2025/CNeuroMod because it provides multimodal movie stimuli, fMRI responses, and an existing benchmark target.
- Frozen stimulus feature extraction with independent encoder choices.
- Feature cache stored on disk by dataset, stimulus id, encoder id, layer id, and timebase.
- Original PyTorch `BrainEncoder` with modality projectors, transformer fusion, HRF lag alignment, and subject-aware heads.
- Train/validation split, checkpointing, and Pearson correlation metrics.
- README that states this is fMRI response prediction, not diagnosis or mind reading.

### Out of Scope / Non-Goals

- No TRIBE wrapper or TRIBE weights.
- No full foundation model training from raw internet video/audio/text.
- No clinical decision support.
- No personalized predictions for private users.
- No commercial claims until every dataset, stimulus, and encoder license is verified.
- No whole-brain 70k-voxel target until the parcel/surface MVP is validated.

## Data Strategy

### Best first dataset

Use **Algonauts 2025 / CNeuroMod** first. It is a direct benchmark for predicting fMRI responses to multimodal movies. The challenge page says the training data includes 65 hours of movie stimuli and fMRI responses for four subjects, with 1,000 functionally defined brain parcels, and says the challenge data is distributed under CC0.

Why this matters:

- It gives us video, audio, transcript, and fMRI alignment.
- It avoids starting with raw hospital data.
- It has an external leaderboard-style metric.
- The 1,000 parcel output is tractable.

### Dataset expansion candidates

| Dataset/paper | Modality fit | Use | Risk |
|---|---|---|---|
| Algonauts 2025 / CNeuroMod | Video + audio + transcripts + fMRI | First benchmark and MVP target. | Stimulus copyright and challenge format details must be followed. |
| BOLD Moments Dataset, Lahner et al. 2024 | Short naturalistic videos + whole-brain fMRI | Good for dynamic visual event prediction. | Short clips may not train language/audio pathways well. |
| LeBel et al. 2023 natural language fMRI | Spoken narrative/language fMRI | Train/evaluate language pathway. | Language-only distribution differs from multimodal video. |
| Narratives dataset, 2021 | Spoken stories across many subjects/scans | Broader language evaluation. | Not a full video/audio/visual benchmark. |
| Wen et al. 2017 dynamic natural vision | Natural movie fMRI | Visual pathway evaluation and historical baseline. | Small subject count and older preprocessing conventions. |

## Data Model / Schema Changes

No database for MVP. Use file-based manifests:

```text
data/
  raw/                  # external datasets, never committed
  bids/                 # BIDS-formatted or symlinked datasets
  derivatives/          # fMRIPrep or provided preprocessed derivatives
  manifests/
    stimuli.parquet
    fmri_targets.parquet
    splits.parquet
features/
  <dataset>/<encoder>/<layer>/<stimulus_id>.zarr
runs/
  <run_id>/
    config.yaml
    checkpoints/
    metrics.jsonl
    predictions/
```

Manifest minimum fields:

```text
dataset
subject_id
session_id
run_id
stimulus_id
stimulus_type
stimulus_uri
transcript_uri
fmri_uri
target_space
tr_seconds
feature_hz
hrf_offset_seconds
license_tag
split
```

## Implementation Plan

1. Create a Python research scaffold: `pyproject.toml`, `src/brainencoder`, `scripts`, `configs`, `tests`.
2. Add dataset manifest types and validation. Do not download data in code.
3. Implement a toy synthetic dataset to validate tensor shapes and training loop.
4. Implement feature-cache interfaces for text/audio/video encoders.
5. Implement original `BrainEncoder` modules:
   - `LayerAggregator`
   - `ModalityProjector`
   - `TemporalFusionTransformer`
   - `SubjectRegressionHead`
   - `HrfAligner`
6. Train a baseline on mocked/synthetic features.
7. Integrate Algonauts 2025 data manually after license/storage setup.
8. Train a small parcel model and report Pearson correlation by subject and parcel.
9. Only then add more datasets and a fsaverage5 surface target.

## Validation Plan

- **Unit tests:** Tensor shapes, missing modality zero-fill, layer aggregation, HRF offset, subject head indexing, metric correctness.
- **Smoke test:** Train on synthetic data where the ground truth is known and verify loss drops.
- **Dataset validation:** Manifest completeness, no committed raw medical/media files, all licenses recorded.
- **Model validation:** Pearson correlation by parcel/vertex, subject, and held-out stimulus.
- **OOD validation:** Hold out whole stimulus families, not random windows only.
- **Ablations:** Text-only, audio-only, video-only, fusion without Transformer, linear ridge baseline.
- **Scientific sanity checks:** Visual cortex should respond most to visual features; auditory cortex to audio; language network to transcript/speech features. Treat failures as pipeline bugs until disproven.

## Risks and Mitigations

| Risk | Severity | Mitigation | Owner |
|---|---|---|---|
| Public papers are not enough; actual aligned fMRI data is required. | High | Start with Algonauts/CNeuroMod and public datasets with explicit access terms. | Research |
| Dataset/stimulus licenses block commercial use. | High | Track license per dataset and per stimulus; isolate commercial roadmap. | Founder/legal |
| Copying Meta implementation creates IP/license risk. | Medium | Write original code from this architecture spec; do not import TRIBE. | Engineering |
| Pretrained encoders have incompatible licenses. | Medium | Review LLaMA, V-JEPA2, Wav2Vec-BERT, and alternatives before training. | Founder/legal |
| Compute cost is underestimated. | Medium | Cache frozen features; start with parcels and small transformer; scale only after correlation improves. | Engineering |
| fMRI preprocessing noise dominates signal. | High | Prefer benchmark-provided preprocessed data first; use BIDS/fMRIPrep only when raw MRI is necessary. | Research |
| Misleading medical/brain claims. | High | Position as encoding-model research; no diagnosis, treatment, hidden-thought decoding, or persuasion claims. | Product |
| Privacy risk if using non-public medical data. | High | Do not ingest private clinical data without consent, IRB/legal review, de-identification, and access controls. | Founder/legal |

## Implementation Decision

**Prototype first.** Build the clean-room architecture and train it on synthetic data, then Algonauts 2025. Do not build a production app or commercial product until we have:

- verified dataset and encoder licenses;
- reproduced a meaningful Pearson-correlation baseline;
- documented preprocessing and validation;
- decided whether the product is research-only or commercial.

## Open Questions

- Is the goal research-only, commercial, or eventually clinical?
- Are we allowed to use LLaMA/V-JEPA/Wav2Vec-family encoders, or do we need permissive-license alternatives?
- What GPU/VRAM and storage are available?
- Do we want first output space to be 1,000 parcels, fsaverage5 surface, or volumetric voxels?
- Should strict clean-room implementation require a separate engineer who has not inspected Meta's public source?

## Sources

- Meta AI Research, "A foundation model of vision, audition, and language for in-silico neuroscience", https://ai.meta.com/research/publications/a-foundation-model-of-vision-audition-and-language-for-in-silico-neuroscience/, accessed 2026-05-07. Supports TRIBE v2 scope, data scale, and research claims.
- facebookresearch/tribev2 GitHub repository, https://github.com/facebookresearch/tribev2, accessed 2026-05-07. Supports public project structure, package purpose, and training entry points.
- facebookresearch/tribev2 `model.py`, https://github.com/facebookresearch/tribev2/blob/main/tribev2/model.py, accessed 2026-05-07. Supports the public architecture pattern: projectors, Transformer encoder, time embeddings, modality dropout, low-rank head, and subject layers.
- facebookresearch/tribev2 `grids/defaults.py`, https://github.com/facebookresearch/tribev2/blob/main/tribev2/grids/defaults.py, accessed 2026-05-07. Supports public training defaults: encoders, 2 Hz features, fMRI offset, fsaverage5 projection, model width/depth, optimizer, and metrics.
- facebookresearch/tribev2 `demo_utils.py`, https://github.com/facebookresearch/tribev2/blob/main/tribev2/demo_utils.py, accessed 2026-05-07. Supports event dataframe shape and pretrained inference flow, used here only to understand public interfaces.
- facebook/tribev2 Hugging Face model card, https://huggingface.co/facebook/tribev2, accessed 2026-05-07. Supports named feature extractors, average-subject fsaverage5 output, gated text encoder access, and CC BY-NC 4.0 license.
- Algonauts Project 2025 Challenge, https://algonautsproject.com/2025/challenge.html, accessed 2026-05-07. Supports CNeuroMod multimodal movie benchmark and challenge structure.
- Algonauts Project 2025 Brain Data, https://algonautsproject.com/2025/braindata.html, accessed 2026-05-07. Supports fMRI measurement details, 1,000 parcel target, and CC0 challenge-data statement.
- Lahner et al., "Modeling short visual events through the BOLD moments video fMRI dataset and metadata", Nature Communications, https://www.nature.com/articles/s41467-024-50310-3, accessed 2026-05-07. Supports BOLD Moments as a dynamic video fMRI dataset.
- LeBel et al., "A natural language fMRI dataset for voxelwise encoding models", Scientific Data, https://www.nature.com/articles/s41597-023-02437-z, accessed 2026-05-07. Supports language fMRI dataset option.
- Nastase et al., "The Narratives fMRI dataset for evaluating models of naturalistic language comprehension", Scientific Data, https://www.nature.com/articles/s41597-021-01033-3, accessed 2026-05-07. Supports broader spoken-story fMRI benchmark option.
- Wen et al., "Neural Encoding and Decoding with Deep Learning for Dynamic Natural Vision", Cerebral Cortex / PMC, https://pmc.ncbi.nlm.nih.gov/articles/PMC6215471/, accessed 2026-05-07. Supports dynamic natural-vision fMRI baseline.
- BIDS, "The Brain Imaging Data Structure", https://bids.neuroimaging.io/index.html, accessed 2026-05-07. Supports standardized neuroimaging dataset organization.
- fMRIPrep documentation, https://fmriprep.org/, accessed 2026-05-07. Supports standard fMRI preprocessing workflow and BIDS dependency.
