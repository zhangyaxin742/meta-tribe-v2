# BrainEncoder-0

Local clean-room research prototype for a TRIBE-like multimodal fMRI encoding
baseline. The current app is synthetic-only: uploaded media is stored locally as
metadata and used to seed deterministic placeholder features. It does not use
Meta TRIBE code or weights, does not load `facebook/tribev2`, and is not a
validated neuroscience, medical, diagnostic, or mind-reading system.

## Local development

```powershell
cmd /c npm.cmd install
cmd /c npm.cmd run dev
```

The web app starts on `http://127.0.0.1:3000`.

Run the Python backend directly:

```powershell
$env:PYTHONPATH='src'
python -m brainencoder.cli validate-config configs\synthetic.yaml
python -m brainencoder.cli train --config configs\synthetic.yaml
python -m brainencoder.cli inspect-run runs\<run_id>
```

Runtime artifacts are written to `uploads/` and `runs/`, both gitignored.
