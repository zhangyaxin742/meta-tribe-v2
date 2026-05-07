# PRD: BrainEncoder-0 Research Baseline

**Status:** Draft  
**Owner:** Founder / research engineering  
**Date:** 2026-05-07  
**Feature slug:** `brainencoder-0-research-baseline`  
**Related docs/code:** `docs/technical-research/2026-05-07-clean-room-tribe-like-architecture.md`  
**Decision:** Build prototype-first research baseline  

---

## 1. BLUF

Build `BrainEncoder-0`, a clean-room local research baseline that proves our multimodal fMRI encoding architecture can train end-to-end on synthetic tensors and produce reproducible metrics/artifacts. The smallest shippable slice is a Python CLI plus model/data contracts for text/audio/video feature tensors, subject-aware fMRI targets, training, evaluation, and run artifacts. The biggest risk is confusing a scaffolded synthetic baseline with a validated neuroscience model; real Algonauts/CNeuroMod data integration is explicitly a follow-up after licensing, storage, and data-access setup.

| Item | Answer |
|---|---|
| User problem | The team wants to build a TRIBE-like model without wrapping Meta TRIBE, but there is no repo structure, model contract, or validation harness yet. |
| Primary user | Research engineer implementing the first clean-room model baseline. |
| MVP scope | Local Python research package that trains/evaluates an original multimodal-to-fMRI model on deterministic synthetic data and writes artifacts. |
| Non-goals | No TRIBE wrapper/weights, no real fMRI ingestion, no web UI, no clinical/commercial claims. |
| Success metric | A fresh checkout can run unit tests and one synthetic training command that writes config, checkpoint, metrics, and predictions with loss decreasing on a known target. |
| Engineering risk | Shape/timebase errors across multimodal features and fMRI targets can silently invalidate later dataset work. |
| Design risk | CLI/reporting could hide whether outputs are synthetic, research-only, or scientifically valid. |
| Launch risk | Users may overinterpret "BrainEncoder" as a real brain model before benchmark validation. |

### Assumptions

| Assumption | Why acceptable for this PRD | Owner to verify later |
|---|---|---|
| This slice is research-only. | User asked for PRD/buildout, not commercial launch; TRIBE-like work has major license and medical-data constraints. | Founder/legal |
| First shippable feature can be CLI/backend, not UI. | The repo has no app shell and the immediate blocker is model/data validation. | Engineering |
| Synthetic data is the correct first validation step. | It proves contracts/training behavior without downloading fMRI or copyrighted movie stimuli. | Research engineering |
| Python 3.11 is acceptable. | Prior technical report recommended Python 3.11+; PyTorch stable supports Python 3.10+ as of access date. | Engineering |
| Real Algonauts/CNeuroMod data integration is next PRD. | It materially changes data access, storage, benchmarking, and license handling. | Founder/research |

## 2. Problem

### Current state

- The repo has only `README.md`, `.gitignore`, local agent skills, and research docs.
- There is no Python package, tensor schema, model module, training command, test strategy, dataset manifest, artifact layout, or metric convention.
- The clean-room architecture report defines a feasible direction but is not implementable without product-level boundaries and acceptance criteria.

### Why now

- A clean-room scaffold gives the team a concrete build target without importing TRIBE code or weights.
- Synthetic validation prevents wasted work on fMRI data plumbing before the architecture contracts are correct.
- A narrow baseline establishes the reusable conventions needed by the follow-up Algonauts/CNeuroMod PRD.

## 3. Goal / Non-goals

### Goals

- Define the first shippable local research capability for `BrainEncoder-0`.
- Make tensor shapes, configs, artifacts, metrics, and failure behavior explicit enough for engineering implementation.
- Keep the project legally and scientifically honest by labeling all outputs as synthetic/unvalidated until real benchmark data is integrated.

### Non-goals

- Do not wrap, import, or load Meta `tribev2` code or `facebook/tribev2` weights.
- Do not download, bundle, or ingest real fMRI, medical, or movie-stimulus data in this feature.
- Do not implement a web app, hosted API, queue, database, auth, or visualization dashboard.
- Do not train from raw videos/audio/transcripts in this slice.
- Do not claim clinical, diagnostic, personalized, commercial, mind-reading, or "brain clone" capability.
- Do not target fsaverage5, 20k vertices, whole-brain voxels, or leaderboard submission yet.

## 4. Target Users And Use Cases

| User | Use case | Trigger | Desired outcome |
|---|---|---|---|
| Research engineer | Validate that original model modules connect correctly. | Starts a synthetic training run. | Loss decreases, checkpoint and metrics are written, tensor shapes are documented. |
| ML researcher | Inspect architecture assumptions before real data work. | Opens config and run artifacts. | Can see modalities, hidden size, output size, HRF offset, and evaluation metrics. |
| Founder/product owner | Verify the project has a credible clean-room first milestone. | Reviews PRD/results. | Understands what shipped and what remains unvalidated. |
| Future dataset integrator | Add Algonauts/CNeuroMod in a later slice. | Reads schema/contracts. | Can map real manifests and cached features into the same interfaces. |

## 5. MVP Scope

### In scope

- Python research package scaffold for `brainencoder`.
- Config-driven synthetic dataset generator for multimodal feature tensors and fMRI-like targets.
- Original PyTorch model modules:
  - `LayerAggregator`
  - `ModalityProjector`
  - `TemporalFusionTransformer`
  - `SubjectRegressionHead`
  - `HrfAligner`
- CLI commands for config validation, synthetic training, synthetic evaluation, and artifact inspection.
- Run artifact layout under `runs/<run_id>/`.
- Metrics: MSE, Pearson correlation, loss curve, wall-clock duration, parameter count, seed, config hash.
- Unit and smoke tests that run without external datasets or network access.
- README updates that clearly state research-only/synthetic status.

### Out of scope

- Real Algonauts/CNeuroMod download, ingestion, or submission.
- Feature extraction from actual video/audio/text files.
- Hugging Face, Meta, Codabench, cloud storage, or W&B integration.
- GPU-specific optimization beyond detecting/reporting available device.
- Medical data handling, user accounts, consent workflow, PHI/PII storage, or IRB process.

### Release shape

- **MVP:** Local CLI/backend baseline that proves model contracts and synthetic training.
- **V1 follow-up:** Algonauts/CNeuroMod manifest ingestion and feature cache integration.
- **Future:** Real multimodal feature extraction, parcel benchmark training, surface/vertex outputs, visualization, and hosted experiment tracking.

## 6. User Experience And Flow

This feature is a CLI-first research workflow. There is no graphical UI in scope.

### Entry points

- Developer runs commands from the repo root.
- No login, network, or external dataset is required.
- Default state is an empty repo after package scaffold and dependencies are installed.

### Core flow

1. User runs `brainencoder validate-config configs/synthetic.yaml`.
2. System validates schema, modality dimensions, target shape, output directory, seed, and synthetic-data settings.
3. User runs `brainencoder train --config configs/synthetic.yaml`.
4. System creates a unique `run_id`, writes resolved config, trains on deterministic synthetic data, and streams concise progress.
5. System writes checkpoint, metrics, predictions, and summary JSON under `runs/<run_id>/`.
6. User runs `brainencoder inspect-run runs/<run_id>`.
7. System prints a summary showing synthetic status, model shape, final metrics, artifacts, and warnings.

### State requirements

| State | Required behavior | Copy/content | Notes |
|---|---|---|---|
| Empty | If no runs exist, inspection lists no artifacts and points to the synthetic config. | `No runs found. Start with configs/synthetic.yaml.` | No hidden network/download prompt. |
| Loading | Training prints epoch/step, loss, Pearson, elapsed time, device, and output path. | `Training synthetic baseline...` | Avoid verbose tensor dumps by default. |
| Success | Run summary includes `synthetic=true`, config hash, final metrics, checkpoint path, and prediction shape. | `Synthetic baseline completed.` | Must not imply real fMRI validation. |
| Error | Validation/training errors include field/path, expected shape/type, and remediation. | `Config error: target.output_dim must be positive.` | No generic stack trace unless `--debug`. |
| Permission denied | Filesystem write/read denial fails before training where possible. | `Cannot write runs directory: <path>.` | Applies to local permissions, not auth. |
| Offline/degraded | Offline mode is normal; commands must not require network. | `No external integrations used for this run.` | Dependency installation is outside runtime. |

### UX principles

- Make synthetic/unvalidated status visible in every run summary.
- Prefer fail-fast validation over partial artifact creation.
- Keep output concise enough for repeated research iteration.

### Accessibility and responsive behavior

- CLI commands must return meaningful exit codes for automation.
- Progress and errors must be readable as plain text and not rely on color alone.
- Long-running commands must emit periodic text progress and support `Ctrl+C` cleanup without corrupting completed artifacts.
- No mobile/responsive UI requirements apply because this slice has no graphical interface.

## 7. Functional Requirements

| ID | Requirement | Priority | Acceptance signal |
|---|---|---|---|
| FR-1 | The system must provide a Python package named `brainencoder` with importable model, data, metrics, and CLI modules. | P0 | `python -c "import brainencoder"` succeeds in the project environment. |
| FR-2 | The system must validate an experiment config before training. | P0 | Invalid modality dimensions, target dimensions, missing run directory, or invalid seed produce actionable errors and non-zero exit codes. |
| FR-3 | The system must generate deterministic synthetic multimodal feature batches for text, audio, video, subject IDs, and fMRI-like targets. | P0 | Same config and seed produce identical first batch hash. |
| FR-4 | The system must implement an original multimodal model with layer aggregation, modality projection, temporal fusion, HRF alignment, and subject-aware regression head. | P0 | Unit tests verify expected tensor shapes for each module. |
| FR-5 | The system must train on synthetic data and reduce validation MSE on a known deterministic target mapping. | P0 | Smoke test shows validation MSE decreases by at least 50% from first to final logged value on fixture config. |
| FR-6 | The system must compute Pearson correlation over output targets and timesteps. | P0 | Metric test matches a known NumPy fixture within tolerance. |
| FR-7 | The system must write all run artifacts to a unique run directory. | P0 | Each training run creates `config.resolved.yaml`, `metrics.jsonl`, `summary.json`, `checkpoints/final.pt`, and `predictions/synthetic_eval.npz`. |
| FR-8 | The system must mark artifacts generated from synthetic data. | P0 | `summary.json` contains `data_source: "synthetic"` and `validated_on_real_fmri: false`. |
| FR-9 | The system must provide `inspect-run` output for completed and failed runs. | P1 | CLI prints status, metrics, config hash, artifacts, and warnings. |
| FR-10 | The system must stop users from accidentally passing raw medical or movie data to the synthetic command. | P1 | `train --config configs/synthetic.yaml` rejects config values that reference `data/raw` or external media paths. |
| FR-11 | The system should support CPU execution for the small synthetic fixture. | P1 | Smoke command completes on CPU with reduced dimensions. |
| FR-12 | The system should detect CUDA availability and record device metadata when present. | P2 | `summary.json` includes device type/name when available. |

## 8. Non-functional Requirements

| Category | Requirement | Target |
|---|---|---|
| Performance | Small synthetic smoke training must complete quickly on CPU. | <= 10 minutes on a normal developer laptop for fixture config. |
| Reliability | Failed runs must leave a readable `summary.json` when the run directory was created. | 100% for validation/training failures after run start. |
| Reproducibility | Same seed/config/environment should produce stable synthetic data and comparable metrics. | First batch hash identical; final metric drift documented if hardware nondeterminism applies. |
| Security | No secrets, tokens, external credentials, raw medical data, or copyrighted media are required or stored. | Verified by docs and tests. |
| Privacy | MVP must not process private user, patient, or medical records. | Synthetic-only enforcement. |
| Observability | Training and evaluation must emit machine-readable metrics. | `metrics.jsonl` and `summary.json` present every completed run. |
| Maintainability | Core contracts must be typed and tested. | Type hints on public dataclasses/config objects; unit coverage for shape logic. |

## 9. Data, API, And Integration Contracts

### Data model

| Entity | Fields | Owner | Validation | Retention |
|---|---|---|---|---|
| `ExperimentConfig` | `run_name:string`, `seed:int`, `device:auto|cpu|cuda`, `model:ModelConfig`, `synthetic:SyntheticDataConfig`, `training:TrainingConfig`, `artifacts:ArtifactConfig` | CLI/config loader | Required fields, positive dims, supported modality names, output path writable | Committed sample config; user-created configs retained by repo/user |
| `ModelConfig` | `hidden_dim:int`, `depth:int`, `num_heads:int`, `dropout:float`, `modalities:list`, `output_dim:int`, `num_subjects:int`, `hrf_offset_seconds:float`, `feature_hz:float`, `target_hz:float` | Model module | Dims > 0, `hidden_dim` divisible by `num_heads`, rates > 0 | Stored in run config |
| `SyntheticDataConfig` | `num_subjects:int`, `num_samples:int`, `segment_seconds:float`, `feature_hz:float`, `target_hz:float`, `feature_dims:{modality:int}`, `num_layers:{modality:int}`, `noise_std:float`, `target_mapping:string` | Data module | No external file paths; dims and samples bounded for fixture | Stored in run config |
| `FeatureBatch` | `features:{modality:float32[B,L,D,T]}`, `subject_id:int64[B]`, `target_fmri:float32[B,O,T_target]`, `metadata:dict` | Data loader | Shapes match config; modality keys match model config | In memory only |
| `RunArtifact` | `run_id:string`, `config_hash:string`, `data_source:string`, `checkpoint_uri:path`, `metrics_uri:path`, `prediction_uri:path`, `created_at:datetime` | Artifact writer | Unique run dir; no overwrite unless explicit `--resume` later | Local filesystem until user deletes |
| `MetricsRecord` | `step:int`, `epoch:int`, `split:train|val`, `mse:float`, `pearson:float`, `lr:float`, `elapsed_seconds:float` | Training loop | Numeric, finite values; step monotonic | `runs/<run_id>/metrics.jsonl` |

### CLI surface

| Command/action | Input | Output | Auth | Failure behavior |
|---|---|---|---|---|
| `brainencoder validate-config <path>` | YAML config path | Text summary, exit code 0/1 | None | Lists all schema errors; writes no artifacts |
| `brainencoder train --config <path>` | Valid synthetic config | Run directory with config, metrics, checkpoint, predictions, summary | None | Non-zero exit; writes failed summary if run started |
| `brainencoder eval --run <path>` | Completed run dir | Evaluation metrics appended or separate eval summary | None | Fails if checkpoint/config missing or synthetic status inconsistent |
| `brainencoder inspect-run <path>` | Run dir | Plain-text run summary | None | Fails with missing files list |

### Artifact schema

```text
runs/
  <run_id>/
    config.resolved.yaml
    summary.json
    metrics.jsonl
    checkpoints/
      final.pt
    predictions/
      synthetic_eval.npz
```

Minimum `summary.json`:

```json
{
  "run_id": "string",
  "status": "completed | failed | interrupted",
  "data_source": "synthetic",
  "validated_on_real_fmri": false,
  "config_hash": "string",
  "model": {
    "hidden_dim": 384,
    "depth": 4,
    "output_dim": 1000,
    "modalities": ["text", "audio", "video"]
  },
  "metrics": {
    "final_val_mse": 0.0,
    "final_val_pearson": 0.0,
    "best_step": 0
  },
  "warnings": ["string"]
}
```

### External integrations

| Integration | Purpose | Auth | Webhooks/events | Rate limits/costs | Failure handling |
|---|---|---|---|---|---|
| None in MVP | Keep baseline local and clean-room. | None | None | No external runtime costs. | Commands must not attempt network access. |

### Migration/backfill

- No database migration.
- No backfill.
- Existing docs remain intact.
- Later real-data PRDs must preserve this config/artifact contract or explicitly version it.

## 10. AI / Automation Behavior

### AI job

Train and evaluate an original neural encoding model that maps synthetic multimodal feature tensors and subject IDs to synthetic fMRI-like target responses.

### Inputs

| Input | Source | Required? | Privacy risk | Validation |
|---|---|---:|---|---|
| Synthetic feature tensors | Deterministic generator | Yes | Low | Shape/range/seed validated |
| Synthetic target fMRI tensor | Deterministic generator | Yes | Low | Shape and finite values validated |
| Subject IDs | Deterministic generator | Yes | Low | IDs in `[0, num_subjects)` |
| Experiment config | Local YAML | Yes | Low | Schema validation |
| Real fMRI/media files | Not allowed in MVP | No | High | Rejected by synthetic command |

### Output schema

- Checkpoint: PyTorch `state_dict` plus config metadata.
- Metrics: JSON Lines records with `step`, `epoch`, `split`, `mse`, `pearson`, `lr`, `elapsed_seconds`.
- Predictions: `.npz` containing `predictions`, `targets`, `subject_ids`, and `timesteps`.
- Summary: JSON object shown above.

### Guardrails

- Do not label synthetic results as neuroscience performance.
- Do not accept private medical files, patient records, or external media as inputs.
- Do not call the model a "brain clone" in generated summaries.
- Do not require TRIBE code, TRIBE weights, Hugging Face tokens, or network access.
- Do not silently continue when modality/timebase shapes disagree.

### Fallback behavior

- If GPU is unavailable, run fixture config on CPU and record `device: cpu`.
- If training diverges or metrics become non-finite, stop the run, mark it failed, and write diagnostics.
- If artifact writing fails, stop immediately and avoid partial checkpoint claims.

### Evaluation

| Dimension | Pass criteria | Test set/source |
|---|---|---|
| Shape correctness | All model modules pass explicit tensor-shape unit tests. | Synthetic fixtures |
| Learnability | Validation MSE decreases by >= 50% from initial to final value on known synthetic mapping. | Synthetic training smoke test |
| Metric correctness | Pearson implementation matches known fixture within tolerance. | Hand-authored numeric fixture |
| Safety | Summaries state `data_source=synthetic` and `validated_on_real_fmri=false`. | Artifact tests |
| Runtime | Fixture training completes within target time on CPU. | Local smoke test |

## 11. Analytics And Success Metrics

There is no product analytics service in scope. Use local run metrics only.

### Product/research metrics

| Metric | Definition | Target | Instrumentation |
|---|---|---|---|
| First-run success | Fresh environment can validate config and complete synthetic training. | 100% in QA script | CLI exit codes, `summary.json` |
| Synthetic learnability | Percent reduction in validation MSE from first to final logged value. | >= 50% on fixture config | `metrics.jsonl` |
| Metric completeness | Required metric fields present for every logged train/val record. | 100% | Metrics schema test |
| Artifact completeness | Required artifact files present after success. | 100% | Artifact test |
| Clean-room boundary | No runtime import of `tribev2` and no `facebook/tribev2` weight loading. | 100% | Dependency/code review and tests |

### Required events

Local JSON metrics replace hosted analytics.

| Event | Trigger | Properties | Privacy notes |
|---|---|---|---|
| `run_started` | Training begins | `run_id`, `config_hash`, `data_source`, `device`, `seed` | No user data |
| `train_step_logged` | Logging interval | `step`, `epoch`, `split`, `mse`, `pearson`, `lr` | Synthetic only |
| `run_completed` | Training exits successfully | `run_id`, `duration`, `final_val_mse`, `final_val_pearson` | Synthetic only |
| `run_failed` | Training exits unsuccessfully | `run_id`, `error_code`, `stage` | No stack trace unless debug artifact is local |

## 12. Edge Cases And Failure States

| Case | Expected behavior | User-facing copy/action |
|---|---|---|
| Missing config file | Exit before run creation. | `Config file not found: <path>.` |
| Invalid YAML | Exit before run creation with line/field where available. | `Config parse error: <detail>.` |
| Modality dimension mismatch | Validation fails before training. | `video feature shape does not match model input spec.` |
| `hidden_dim` not divisible by attention heads | Validation fails. | `model.hidden_dim must be divisible by model.num_heads.` |
| Requested CUDA but unavailable | Fail unless device is `auto`; `auto` falls back to CPU. | `CUDA requested but unavailable. Use device:auto or install CUDA build.` |
| Non-finite loss | Stop run and write failed summary. | `Training stopped: non-finite loss at step <n>.` |
| User interrupts training | Mark run as interrupted; keep completed metrics; do not claim success. | `Run interrupted. Partial artifacts saved.` |
| Runs directory unwritable | Fail before training. | `Cannot write artifacts to <path>.` |
| Config references real data path | Reject in MVP. | `Real data ingestion is not supported in this feature slice.` |
| Network unavailable | No effect at runtime. | `No network required for this command.` |

## 13. Security, Privacy, And Abuse Considerations

- **Sensitive data:** MVP uses synthetic data only. No private medical data, PHI, personal user data, or copyrighted movie media is processed.
- **Access control:** Local filesystem permissions only. No users, roles, tokens, or hosted service.
- **Secret handling:** No secrets required. The code and docs must not introduce `HF_TOKEN`, API keys, W&B keys, or cloud credentials in this slice.
- **Abuse cases:** Misrepresenting synthetic results as real brain prediction; adding private data paths to config; importing TRIBE weights despite clean-room goal.
- **Mitigations:** Synthetic-only config validation, explicit artifact fields, README disclaimers, dependency/code review, and no network integration.

## 14. Dependencies And Constraints

| Dependency/constraint | Impact | Owner | Status |
|---|---|---|---|
| Python 3.11 project environment | Required for implementation consistency. | Engineering | Assumed |
| PyTorch | Required for neural model/training. | Engineering | Official current install docs checked |
| NumPy/SciPy-style numeric stack | Needed for metrics and `.npz` artifacts. | Engineering | Expected, exact packages TBD in implementation |
| No existing repo app structure | Implementation must scaffold from scratch. | Engineering | Known |
| Algonauts/CNeuroMod data | Follow-up benchmark integration, not MVP. | Research/founder | Official docs checked |
| TRIBE license boundary | Avoid importing/reusing Meta code/weights in implementation. | Engineering/founder | Known risk |
| Hardware unknown | MVP must support small CPU fixture; real training deferred. | Engineering | Open |

### Cost model

| Cost area | MVP assumption | Control |
|---|---|---|
| Runtime compute | Local CPU/GPU only; no paid cloud in MVP. | Keep synthetic fixture small. |
| Storage | Synthetic run artifacts should stay under 100 MB per smoke run unless user increases config sizes. | Config defaults and artifact docs. |
| External services | None. | No network runtime integration. |
| Future real data | Unknown; Algonauts/CNeuroMod storage and GPU training costs deferred to next PRD. | Separate data-integration PRD. |

## 15. Rollout, Migration, And Rollback

- **Rollout:** Merge as local research tooling; no production users or hosted rollout.
- **Migration:** None.
- **Rollback:** Remove the package scaffold and generated sample configs/artifact docs; no persisted shared data or database state exists.
- **Support/ops:** Monitor only via tests and local run artifacts. No on-call, dashboard, or service health requirement.

## 16. Acceptance Criteria

The feature is ready to ship when:

- [ ] `brainencoder validate-config configs/synthetic.yaml` exits 0 and prints the resolved model/data summary.
- [ ] At least three invalid configs fail with actionable errors: bad modality dimension, invalid target output dimension, and unwritable run directory.
- [ ] `brainencoder train --config configs/synthetic.yaml` creates a unique run directory with `config.resolved.yaml`, `metrics.jsonl`, `summary.json`, `checkpoints/final.pt`, and `predictions/synthetic_eval.npz`.
- [ ] `summary.json` includes `data_source: "synthetic"` and `validated_on_real_fmri: false`.
- [ ] Unit tests cover layer aggregation, modality projection, transformer input/output shape, HRF alignment, subject head indexing, config validation, artifact writing, and Pearson metric correctness.
- [ ] Synthetic smoke training reduces validation MSE by at least 50% on the fixture config.
- [ ] The codebase has no runtime dependency on `tribev2` and does not load `facebook/tribev2` weights.
- [ ] README or equivalent docs state that this is a synthetic clean-room research baseline, not a validated fMRI model or clinical tool.

## 17. QA / Validation Plan

| Test | Type | Owner | Pass criteria |
|---|---|---|---|
| Config validation happy path | Unit/CLI | Engineering | Fixture config validates with exit 0. |
| Config validation failures | Unit/CLI | Engineering | Known invalid configs exit non-zero with specific field errors. |
| Synthetic data determinism | Unit | Engineering | Same seed/config yields identical first batch hash. |
| Model module shape tests | Unit | Engineering | Expected tensor shapes match contracts. |
| HRF alignment test | Unit | Engineering | Known sequence shifts/pools to expected target timeline. |
| Pearson metric fixture | Unit | Engineering | Metric matches known fixture within tolerance. |
| Synthetic train smoke | Integration | Engineering | Loss decreases >= 50%; required artifacts exist. |
| Interrupt handling | Manual | Engineering | `Ctrl+C` leaves interrupted summary and no success claim. |
| Clean-room dependency check | Manual/code review | Engineering | No `tribev2` import or pretrained TRIBE weight call. |

### Manual QA script

1. Create a fresh Python environment and install project dependencies.
2. Run `brainencoder validate-config configs/synthetic.yaml`.
3. Expected: command exits 0 and prints modality dims, output dim, subject count, feature/target rates, and artifact path.
4. Run `brainencoder train --config configs/synthetic.yaml`.
5. Expected: training logs progress and completes with a run directory.
6. Open `runs/<run_id>/summary.json`.
7. Expected: status is `completed`, data source is `synthetic`, real fMRI validation is `false`, and final metrics are finite.
8. Run `brainencoder inspect-run runs/<run_id>`.
9. Expected: summary prints artifacts, final metrics, synthetic warning, and no stack traces.
10. Run the test suite.
11. Expected: all unit and smoke tests pass without network access or external datasets.

## 18. Risks And Open Questions

### Risks

| Risk | Severity | Mitigation | Decision needed? |
|---|---|---|---|
| Synthetic success is mistaken for scientific validity. | High | Every artifact/docs page labels synthetic status and real fMRI validation false. | No |
| Shape contracts are overfit to synthetic data and fail with Algonauts. | Medium | Mirror Algonauts-compatible dimensions/timebase fields in config, but integrate real data in a separate PRD. | No |
| Clean-room boundary is weakened by prior public TRIBE inspection. | Medium | Implementation should use this PRD and original design, not copy source; stricter legal clean-room may require separate implementer. | Yes, if commercial/IP-sensitive |
| CPU smoke target is too slow with transformer defaults. | Medium | Use small fixture config; keep larger model sizes documented but disabled by default. | No |
| Future encoder/dataset licenses block commercial use. | High | Defer real-data and encoder integration until license review. | Yes, before real dataset work |
| The "BrainEncoder" name still implies too much. | Low | README and outputs use "synthetic research baseline" language. | No |

### Open questions

| Question | Why it matters | Default assumption | Owner |
|---|---|---|---|
| Is the project intended for commercial use later? | Changes clean-room/legal standards and dependency choices. | Research-only for MVP. | Founder |
| What hardware should the real benchmark target? | Determines model size and batch defaults. | CPU-compatible synthetic fixture; GPU deferred. | Engineering |
| Should strict clean-room implementation be assigned to someone who has not inspected Meta source? | Reduces IP risk if commercialization is planned. | Not required for research prototype. | Founder/legal |
| Which real dataset is first after MVP? | Determines next PRD and contracts. | Algonauts 2025/CNeuroMod. | Research |

## 19. Sources And Fact-check Notes

| Claim/assumption | Source | Date accessed | Confidence |
|---|---|---|---|
| The local repo has no app/package/model scaffold yet. | Local repo inspection: `README.md`, docs only | 2026-05-07 | High |
| Clean-room recommendation is frozen multimodal encoders, temporal fusion, and subject-aware fMRI head, starting with synthetic then Algonauts. | `docs/technical-research/2026-05-07-clean-room-tribe-like-architecture.md` | 2026-05-07 | High |
| TRIBE v2 predicts fMRI responses to video/audio/text and maps multimodal representations to cortical surface; release is CC BY-NC 4.0. | Hugging Face model card, https://huggingface.co/facebook/tribev2 | 2026-05-07 | High |
| Algonauts 2025 asks participants to predict brain responses to multimodal naturalistic movies and scores Pearson correlation over parcels/subjects. | Algonauts 2025 Challenge, https://algonautsproject.com/2025/challenge.html | 2026-05-07 | High |
| Algonauts 2025 brain data uses movie visual frames, audio, transcripts, four subjects, MNI-normalized fMRI, and 1,000 functional parcels. | Algonauts 2025 Brain Data, https://algonautsproject.com/2025/braindata.html | 2026-05-07 | High |
| Algonauts 2025 challenge data is distributed under CC0 according to the official brain data page. | Algonauts 2025 Brain Data, https://algonautsproject.com/2025/braindata.html | 2026-05-07 | High |
| BIDS is the current standard reference for MRI/fMRI dataset organization and metadata. | BIDS Specification 1.11.1, https://bids-specification.readthedocs.io/en/stable/modality-specific-files/magnetic-resonance-imaging-data.html | 2026-05-07 | High |
| fMRIPrep is a BIDS-based fMRI preprocessing pipeline with visual reports and standard outputs. | fMRIPrep stable docs, https://fmriprep.org/en/stable/index.html | 2026-05-07 | High |
| Current PyTorch stable install docs state latest stable requires Python 3.10 or later and show stable 2.7.0 at access time. | PyTorch Get Started, https://pytorch.org/get-started/locally/ | 2026-05-07 | High |

## Appendix: Changelog

| Date | Change | Author |
|---|---|---|
| 2026-05-07 | Initial draft | Codex |
