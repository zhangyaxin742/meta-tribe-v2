"use client";

import Link from "next/link";
import { FormEvent, useEffect, useMemo, useState } from "react";

import { errorMessage } from "@/lib/clientError";
import { OVERRIDE_BOUNDS } from "@/lib/runOverrides";
import { BACKENDS, FIXTURE_TIMESTEPS, type BackendName } from "@/lib/runRequest";

const BACKEND_LABELS: Record<BackendName, { title: string; blurb: string }> = {
  synthetic: {
    title: "Synthetic baseline",
    blurb: "Plumbing check only. 64 arbitrary channels with no anatomy behind them."
  },
  visualization_fixture: {
    title: "Visualization fixture",
    blurb:
      "Deterministic fsaverage5-indexed values for testing the renderer. No model is run."
  },
  official: {
    title: "Official TRIBE v2",
    blurb:
      "Predicted average-subject cortical response. Needs a CUDA host; CC BY-NC 4.0, non-commercial."
  }
};

type Upload = {
  upload_id: string;
  original_name: string;
  size_bytes: number;
  created_at: string;
  features_source: string;
};

type Run = {
  run_id: string;
  status: string;
  summary: {
    metrics?: {
      final_val_mse?: number;
      final_val_pearson?: number;
    };
    data_source?: string;
    features_source?: string;
  } | null;
  latest_metric: {
    mse?: number;
    pearson?: number;
    split?: string;
  } | null;
};

const formatNumber = (value: unknown) =>
  typeof value === "number" && Number.isFinite(value) ? value.toFixed(4) : "-";

export default function DashboardPage() {
  const [uploads, setUploads] = useState<Upload[]>([]);
  const [runs, setRuns] = useState<Run[]>([]);
  const [selectedUploadId, setSelectedUploadId] = useState("");
  const [backend, setBackend] = useState<BackendName>("synthetic");
  const [timesteps, setTimesteps] = useState<number>(FIXTURE_TIMESTEPS.default);
  const [licenseAcknowledged, setLicenseAcknowledged] = useState(false);
  const [hiddenDim, setHiddenDim] = useState<number>(OVERRIDE_BOUNDS.hidden_dim.default);
  const [outputDim, setOutputDim] = useState<number>(OVERRIDE_BOUNDS.output_dim.default);
  const [epochs, setEpochs] = useState<number>(OVERRIDE_BOUNDS.epochs.default);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const selectedUpload = useMemo(
    () => uploads.find((upload) => upload.upload_id === selectedUploadId),
    [uploads, selectedUploadId]
  );

  async function refresh() {
    const [uploadResponse, runResponse] = await Promise.all([
      fetch("/api/uploads", { cache: "no-store" }),
      fetch("/api/runs", { cache: "no-store" })
    ]);
    const uploadData = await uploadResponse.json();
    const runData = await runResponse.json();
    if (!uploadResponse.ok) throw new Error(errorMessage(uploadData, "Uploads could not be read."));
    if (!runResponse.ok) throw new Error(errorMessage(runData, "Runs could not be read."));
    setUploads(uploadData.uploads ?? []);
    setRuns(runData.runs ?? []);
    if (!selectedUploadId && uploadData.uploads?.length) {
      setSelectedUploadId(uploadData.uploads[0].upload_id);
    }
  }

  useEffect(() => {
    refresh().catch((err) => setError(String(err)));
    const timer = window.setInterval(() => {
      refresh().catch(() => undefined);
    }, 2500);
    return () => window.clearInterval(timer);
  }, []);

  async function uploadFile(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    setMessage("");
    setBusy(true);
    const form = event.currentTarget;
    const formData = new FormData(form);
    try {
      const response = await fetch("/api/uploads", {
        method: "POST",
        body: formData
      });
      const data = await response.json();
      if (!response.ok) throw new Error(errorMessage(data, "Upload failed."));
      setMessage(`Uploaded ${data.upload.original_name}. Synthetic placeholder features will be used.`);
      setSelectedUploadId(data.upload.upload_id);
      form.reset();
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setBusy(false);
    }
  }

  async function startRun() {
    if (!selectedUploadId) {
      setError("Select or upload a stimulus first.");
      return;
    }
    setError("");
    setMessage("");
    setBusy(true);
    try {
      // Each backend accepts a disjoint set of fields. Official inference
      // loads a pretrained checkpoint, so sending training controls there
      // would describe a job that does not exist.
      const body: Record<string, unknown> = { upload_id: selectedUploadId, backend };
      if (backend === "synthetic") {
        body.overrides = { hidden_dim: hiddenDim, output_dim: outputDim, epochs };
      } else if (backend === "visualization_fixture") {
        body.timesteps = timesteps;
      } else {
        body.license_acknowledged = licenseAcknowledged;
      }

      const response = await fetch("/api/runs", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body)
      });
      const data = await response.json();
      if (!response.ok) throw new Error(errorMessage(data, "Run could not start."));
      setMessage(`Started run ${data.run_id}.`);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Run could not start.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">BrainEncoder-0</p>
          <h1>Local synthetic fMRI encoder lab</h1>
          <p className="muted">
            Uploads seed deterministic placeholder features. Runs are synthetic and not validated on
            real fMRI.
          </p>
        </div>
        <span className="status pending">Local only</span>
      </header>

      <section className="warning">
        No TRIBE code, Meta weights, real multimodal encoders, or medical data are used in this
        build. Treat every metric as a pipeline check, not neuroscience performance.
      </section>

      <div className="grid" style={{ marginTop: 18 }}>
        <div className="stack">
          <section className="panel">
            <h2>Upload stimulus</h2>
            <form onSubmit={uploadFile}>
              <div className="form-row">
                <label htmlFor="file">Local text, audio, or video file</label>
                <input id="file" name="file" type="file" required />
              </div>
              <button className="button" disabled={busy} type="submit">
                Upload
              </button>
            </form>
            <p className="muted" style={{ marginTop: 12 }}>
              Files stay in `uploads/`. They are not encoded; metadata only changes the synthetic
              seed.
            </p>
          </section>

          <section className="panel">
            <h2>Launch run</h2>
            <fieldset className="backend-choice">
              <legend>Backend</legend>
              {BACKENDS.map((name) => (
                <label key={name} className={backend === name ? "backend selected" : "backend"}>
                  <input
                    type="radio"
                    name="backend"
                    value={name}
                    checked={backend === name}
                    onChange={() => setBackend(name)}
                  />
                  <span>
                    <strong>{BACKEND_LABELS[name].title}</strong>
                    <span className="muted">{BACKEND_LABELS[name].blurb}</span>
                  </span>
                </label>
              ))}
            </fieldset>
            <div className="form-row">
              <label htmlFor="upload">Upload</label>
              <select
                id="upload"
                value={selectedUploadId}
                onChange={(event) => setSelectedUploadId(event.target.value)}
              >
                <option value="">Select upload</option>
                {uploads.map((upload) => (
                  <option key={upload.upload_id} value={upload.upload_id}>
                    {upload.original_name}
                  </option>
                ))}
              </select>
            </div>
            {backend === "visualization_fixture" ? (
              <div className="form-row">
                <label htmlFor="timesteps">Timesteps</label>
                <input
                  id="timesteps"
                  min={FIXTURE_TIMESTEPS.min}
                  max={FIXTURE_TIMESTEPS.max}
                  type="number"
                  value={timesteps}
                  onChange={(event) => setTimesteps(Number(event.target.value))}
                />
              </div>
            ) : null}

            {backend === "official" ? (
              <div className="form-row">
                <label htmlFor="license">Licence</label>
                <label className="checkbox">
                  <input
                    id="license"
                    type="checkbox"
                    checked={licenseAcknowledged}
                    onChange={(event) => setLicenseAcknowledged(event.target.checked)}
                  />
                  <span>
                    I will use this for non-commercial purposes only, under CC BY-NC 4.0.
                  </span>
                </label>
              </div>
            ) : null}

            {/* Training controls belong to the synthetic pipeline alone.
                Loading a pretrained checkpoint is not a configurable job. */}
            {backend === "synthetic" ? (
              <>
            <div className="form-row">
              <label htmlFor="hidden">Hidden dimension</label>
              <input
                id="hidden"
                min={OVERRIDE_BOUNDS.hidden_dim.min}
                max={OVERRIDE_BOUNDS.hidden_dim.max}
                step={OVERRIDE_BOUNDS.hidden_dim.step}
                type="number"
                value={hiddenDim}
                onChange={(event) => setHiddenDim(Number(event.target.value))}
              />
            </div>
            <div className="form-row">
              <label htmlFor="output">Synthetic output parcels</label>
              <input
                id="output"
                min={OVERRIDE_BOUNDS.output_dim.min}
                max={OVERRIDE_BOUNDS.output_dim.max}
                step={OVERRIDE_BOUNDS.output_dim.step}
                type="number"
                value={outputDim}
                onChange={(event) => setOutputDim(Number(event.target.value))}
              />
            </div>
            <div className="form-row">
              <label htmlFor="epochs">Epochs</label>
              <input
                id="epochs"
                min={OVERRIDE_BOUNDS.epochs.min}
                max={OVERRIDE_BOUNDS.epochs.max}
                step={OVERRIDE_BOUNDS.epochs.step}
                type="number"
                value={epochs}
                onChange={(event) => setEpochs(Number(event.target.value))}
              />
            </div>
              </>
            ) : null}
            <button
              className="button"
              disabled={busy || !selectedUpload || (backend === "official" && !licenseAcknowledged)}
              onClick={startRun}
            >
              Start run
            </button>
          </section>
        </div>

        <section className="panel">
          <h2>Runs</h2>
          {message ? <div className="warning">{message}</div> : null}
          {error ? <div className="error">{error}</div> : null}
          {!runs.length ? (
            <p className="muted">No runs found. Upload a stimulus and start a synthetic run.</p>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Run</th>
                    <th>Status</th>
                    <th>MSE</th>
                    <th>Pearson</th>
                    <th>Data</th>
                  </tr>
                </thead>
                <tbody>
                  {runs.map((run) => {
                    const finalMse =
                      run.summary?.metrics?.final_val_mse ?? run.latest_metric?.mse;
                    const finalPearson =
                      run.summary?.metrics?.final_val_pearson ?? run.latest_metric?.pearson;
                    return (
                      <tr key={run.run_id}>
                        <td>
                          <Link href={`/runs/${run.run_id}`}>{run.run_id}</Link>
                        </td>
                        <td>
                          <span className={`status ${run.status}`}>{run.status}</span>
                        </td>
                        <td>{formatNumber(finalMse)}</td>
                        <td>{formatNumber(finalPearson)}</td>
                        <td>{run.summary?.features_source ?? "synthetic_placeholder"}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>
    </main>
  );
}
