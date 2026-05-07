import path from "node:path";

import { RUNS_DIR } from "./localStore";

type Overrides = {
  hidden_dim?: number;
  output_dim?: number;
  epochs?: number;
};

function numberOrDefault(value: unknown, fallback: number, min: number, max: number) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.min(max, Math.max(min, Math.trunc(parsed)));
}

export function makeSyntheticConfig(runId: string, uploadMetadataPath: string, overrides: Overrides) {
  const hiddenDim = numberOrDefault(overrides.hidden_dim, 48, 12, 192);
  const outputDim = numberOrDefault(overrides.output_dim, 64, 8, 512);
  const epochs = numberOrDefault(overrides.epochs, 18, 2, 60);
  return {
    run_name: `web-synthetic-${runId}`,
    seed: 7,
    device: "auto",
    model: {
      hidden_dim: hiddenDim,
      depth: 2,
      num_heads: 4,
      dropout: 0.0,
      modalities: ["text", "audio", "video"],
      output_dim: outputDim,
      num_subjects: 3,
      hrf_offset_seconds: 2.0,
      feature_hz: 2.0,
      target_hz: 1.0
    },
    synthetic: {
      num_subjects: 3,
      num_train_samples: 36,
      num_val_samples: 12,
      segment_seconds: 12.0,
      feature_hz: 2.0,
      target_hz: 1.0,
      feature_dims: {
        text: 12,
        audio: 10,
        video: 14
      },
      num_layers: {
        text: 2,
        audio: 2,
        video: 2
      },
      noise_std: 0.01,
      target_mapping: "linear_subject",
      upload_metadata_uri: uploadMetadataPath
    },
    training: {
      epochs,
      batch_size: 6,
      learning_rate: 0.16,
      log_every: 1
    },
    artifacts: {
      runs_dir: path.relative(process.cwd(), RUNS_DIR) || "runs",
      run_id: runId
    }
  };
}
