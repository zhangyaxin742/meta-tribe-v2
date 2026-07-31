# BrainEncoder-0 (meta-tribe-v2)

A clean-room, local research prototype of a **TRIBE-style multimodal fMRI encoding baseline** — full-stack: a NumPy training pipeline with a typed CLI on the backend, and a Next.js dashboard for launching and inspecting runs.

**Honest scope:** this is synthetic-only. Uploaded media is stored as local metadata and used to seed deterministic placeholder features. It uses no Meta TRIBE code or weights, does not load `facebook/tribev2`, and is not a validated neuroscience, medical, diagnostic, or mind-reading system. It exists to make the *architecture* of a multimodal encoding model concrete and testable end-to-end.

## Architecture

The encoding pipeline (`src/brainencoder/model.py`) mirrors the shape of a real multimodal encoder:

1. **Per-modality projectors** — random-init linear + tanh maps taking text/audio/video feature dims into a shared hidden space, with hidden-dim splitting across modalities.
2. **Layer aggregation** — mean or concat pooling over model layers (`[B, L, D, T]` → `[B, T, D']`), keeping the layer-selection question explicit.
3. **Temporal fusion** — a compact fixed residual temporal mixer standing in for Transformer attention; the integration boundary is kept explicit so a Torch attention implementation can drop in later.
4. **Subject head** — the only trained component in the MVP, so the synthetic smoke test runs in seconds on CPU.

Supporting modules: `config.py` (validated YAML configs), `data.py` (synthetic dataset generation), `training.py` (train loop + checkpointing), `metrics.py`, `artifacts.py` (run directory management), and a `cli.py` exposing `validate-config`, `train`, and `inspect-run`.

## Usage

**Python backend:**
```bash
export PYTHONPATH=src
python -m brainencoder.cli validate-config configs/synthetic.yaml
python -m brainencoder.cli train --config configs/synthetic.yaml
python -m brainencoder.cli inspect-run runs/<run_id>
```

**Web dashboard (Next.js):**
```bash
npm install
npm run dev   # http://127.0.0.1:3000
```

**Tests:**
```bash
pytest tests/
```

Runtime artifacts land in `uploads/` and `runs/` (gitignored).

## Design docs

The `docs/` directory contains the research process behind the build: a technical survey of TRIBE-like architectures, a clean-room architecture plan, and the PRD for this baseline (`docs/prds/`, `docs/technical-research/`, `docs/plans/`).
