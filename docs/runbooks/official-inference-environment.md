# Runbook: provisioning the official TRIBE v2 inference environment

**Status:** written, not yet executed. No step below has been run against real
hardware. Treat every timing and size figure as an estimate until a real run
records the actual numbers in step 9.

This is the only path to satisfying PR 2's external gate: *a documented short
stimulus completes on supported hardware with real, finite, nonconstant
`[T, 20484]` output and recorded hashes.* Everything else in PR 2 is already
verified offline against fakes.

## Before you start

Meta's implementation and weights are **CC BY-NC 4.0**. Non-commercial use
only. If this project ever needs commercial use, that is the separate
clean-room research track in the roadmap, not this runbook.

The output is a **predicted average-subject cortical response**. It is not a
measurement, not a personal scan, and not a diagnosis.

## 1. Choose a machine

| Requirement | Why |
|---|---|
| One NVIDIA GPU, 24 GB VRAM or more | The multimodal encoders plus the model are the memory floor. A 16 GB card may work for short text-only clips; assume it will not for video. |
| 200 GB free disk | The encoder stack and checkpoint are tens of gigabytes, and the cache grows with use. Size the disk before the first download, not after it fails halfway. |
| Ubuntu 22.04 or similar | Simplest path for the NVIDIA driver and ffmpeg. |
| A Hugging Face account with **LLaMA access already approved** | The language encoder is gated. Approval is not instant, so request it first - it is the step most likely to block you for a day. |

Confirm the driver is present and note the CUDA version it reports:

```bash
nvidia-smi
```

If that command is not found, install the NVIDIA driver and reboot before
continuing. Nothing else here will work without it.

## 2. Install Python 3.11 or 3.12

`tribev2`'s dependency graph does not support newer interpreters. The
development host for this project runs 3.14, which is why the gate cannot be
satisfied there.

```bash
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt update
sudo apt install -y python3.12 python3.12-venv ffmpeg
```

`ffmpeg` is needed for audio and video stimuli; readiness reports it as a
named check.

## 3. Create the environment

```bash
git clone <this repository>
cd meta-tribe-v2
python3.12 -m venv .venv-official
source .venv-official/bin/activate
python --version    # must print 3.11.x or 3.12.x
```

## 4. Install torch first, matched to the driver

Install torch **before** `tribev2`. Letting pip resolve torch as a transitive
dependency is how you end up with a CPU-only build on a GPU box, which then
fails much later with a confusing error. Match the URL to the CUDA version
`nvidia-smi` reported:

```bash
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

That must print `True`. If it prints `False`, stop and fix it here - no later
step will recover.

## 5. Install the rest

```bash
pip install -r envs/official/requirements.txt
```

## 6. Authenticate and acknowledge

```bash
huggingface-cli login          # paste a token with read access
export HF_TOKEN="<same token>"
export TRIBE_LICENSE_ACKNOWLEDGED=1     # confirms non-commercial use
export TRIBE_CACHE_DIR=/large/disk/tribev2-cache
```

Accept the terms on the model page and on the gated LLaMA page. Approval on
the LLaMA page is a separate request from the token.

## 7. Run readiness before anything else

```bash
export PYTHONPATH=src
python -m tribe_inference readiness --backend official
```

This prints one line per check and exits non-zero until every check is `ok`:

```
  [ok  ] python_version        3.12
  [FAIL] cuda_device           no CUDA device is visible
         -> Check the NVIDIA driver and that torch was built for this CUDA version.
```

Work down the list until it exits 0. This exists so each failure mode arrives
as a named check with a remediation, rather than as a stack trace from deep
inside a model load ten minutes into a download. Do not skip ahead: every
check here corresponds to a failure that is expensive to diagnose later.

## 8. First run

The first run downloads the encoder stack and can take a long time. Start the
worker, then submit one short clip - **10 to 20 seconds**, and something you
have the rights to use:

```bash
python -m tribe_inference worker --once
```

Watch `runs/<run_id>/progress.jsonl` for stage transitions.

## 9. Record the evidence

A run only counts as passing the gate if all of the following hold. The worker
enforces them, so a published `manifest.json` is itself most of the evidence:

- `manifest.json` exists, meaning the run committed atomically;
- `prediction.timesteps` is roughly the clip length in seconds;
- `predictions.f32` is exactly `timesteps × 20484 × 4` bytes;
- `validation.finite`, `validation.nonconstant`, and
  `validation.hemisphere_order_verified` are all true;
- `model.checkpoint_sha256` and `model.config_sha256` are recorded.

Then capture what only a real run can tell us, and add it to the plan doc:

- cold-start time and warm inference time for the clip;
- peak GPU memory;
- the checkpoint and config hashes;
- the resolved Hugging Face revision.

## 10. If ordering cannot be proven, stop

The worker refuses to publish when the loaded config does not declare
hemisphere ordering, and raises `ordering_unverified` instead. This is
deliberate and is a stop condition in the implementation plan.

A matching vertex count is **not** evidence of ordering. If the ordering is
wrong, every value renders on the wrong side of the brain and the result looks
entirely plausible - which is exactly the failure that must never ship. If you
hit this, confirm the ordering against the official implementation and record
the evidence before changing `verify_index_order`.

---

# Appendix: where to download the mesh and model assets

Short answer: one pip install and one function call gets you everything PR 3 needs. But there's a provenance catch worth knowing before you commit the assets, and I found something that changes the PR 2 picture.

## For the mesh (what PR 3 needs)

Easiest path, in a throwaway venv — nilearn never becomes a project dependency, it just generates the `.bin` files once:

```bash
python -m venv .venv-mesh && .venv-mesh/bin/pip install nilearn
python -c "
from nilearn.datasets import fetch_surf_fsaverage
fs = fetch_surf_fsaverage('fsaverage5')
print(fs.infl_left, fs.infl_right, fs.sulc_left, fs.sulc_right, sep='\n')"
```

That's ~10–20 MB and gives you exactly the four things the conversion script wants. Three sources are viable:

| Source | Gets you | Format | Catch |
|---|---|---|---|
| **nilearn** `fetch_surf_fsaverage('fsaverage5')` | inflated, pial, white, sphere, sulc, curv | GIFTI `.gii` | Licence documented as *"unknown"* |
| **TemplateFlow** `tpl-fsaverage` `den-10k` | pial, white, sphere, sulc, curv | GIFTI `.gii` | **No `inflated`** at den-10k in the file listing |
| **FreeSurfer** direct | everything, canonical | FreeSurfer binary | Free registration, ~10 GB installer |

I'd use nilearn. TemplateFlow has much better provenance hygiene (BIDS-named, versioned, proper repo) but its den-10k set appears to ship `pial`/`white`/`sphere` and not `inflated`, and inflated is what the official TRIBE demo renders on. FreeSurfer is canonical but you'd download 10 GB to extract about 8 MB.

One thing this changes on my side: I'd planned a dependency-free FreeSurfer *binary* reader. nilearn and TemplateFlow both hand you GIFTI, which is XML + base64 + optional gzip — still parseable with only the standard library, just a different reader. Tell me which source you use and I'll write the matching one.

**The provenance catch.** The plan has a stop condition: don't commit mesh assets if source, licence, and provenance can't be established. nilearn lists fsaverage5's licence as *unknown* and says to cite [Fischl et al. 1999](https://nilearn.github.io/dev/modules/description/fsaverage5.html). That's normal for this template — everyone redistributes it — but "unknown" is not the same as "cleared", and the manifest has a `license` field that will say so. If you want that airtight, TemplateFlow is the better-documented origin and it's worth checking whether its `hemi-*_den-10k_inflated` file exists before ruling it out. Your call; I'll record whatever you choose honestly rather than writing "MIT" and moving on.

## Something I found that matters more

I checked the [official model card](https://huggingface.co/facebook/tribev2) to confirm hemisphere ordering. **It does not state it.** It says predictions "live on the fsaverage5 cortical mesh (~20k vertices)" and gives the shape as `(n_timesteps, n_vertices)` — and nothing about which indices are left.

Third-party write-ups do claim the first 10,242 are left, and that's almost certainly right, but it isn't sourced from Meta's own card. That's exactly the claim my worker refuses to act on: it raises `ordering_unverified` and won't publish rather than record `hemisphere_order_verified: false` and ship a map that might be mirrored. So the authoritative place to settle it is the [tribev2 repo](https://github.com/facebookresearch/tribev2) source or the [demo notebook](https://github.com/facebookresearch/tribev2/blob/main/tribe_demo.ipynb) — whatever it does to split `predictions` across the two hemispheres before plotting. If you're grabbing files anyway, that's the one line worth reading, and I can wire `verify_index_order` to it.

## Anything else to download

For PR 3, no — the mesh is all of it, under 20 MB, and it's the last thing blocking the renderer.

For PR 2's real gate on the GPU box, it's all in [the runbook](docs/runbooks/official-inference-environment.md), but the two that bite are **gated LLaMA access on Hugging Face** (request it first, approval isn't instant, and it's the most likely thing to cost you a day) and **disk** — the checkpoint plus encoder stack is tens of gigabytes, so size the volume before the first `from_pretrained` rather than after it dies halfway. Everything else is `ffmpeg`, an HF token, and torch installed *before* `tribev2` so pip doesn't quietly resolve a CPU-only build.

Sources: [nilearn fsaverage5](https://nilearn.github.io/dev/modules/description/fsaverage5.html) · [nilearn fetch_surf_fsaverage](https://nilearn.github.io/dev/modules/generated/nilearn.datasets.fetch_surf_fsaverage.html) · [tpl-fsaverage](https://github.com/templateflow/tpl-fsaverage) · [facebook/tribev2](https://huggingface.co/facebook/tribev2) · [facebookresearch/tribev2](https://github.com/facebookresearch/tribev2)
