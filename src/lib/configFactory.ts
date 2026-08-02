import path from "node:path";

import { RUNS_DIR } from "./localStore.ts";
import { NUM_HEADS, type RunOverrides } from "./runOverrides.ts";

export function makeSyntheticConfig(
  runId: string,
  uploadMetadataPath: string,
  overrides: RunOverrides
) {
  const { hidden_dim: hiddenDim, output_dim: outputDim, epochs } = overrides;
  return {
    run_name: `web-synthetic-${runId}`,
    seed: 7,
    device: "auto",
    model: {
      hidden_dim: hiddenDim,
      depth: 2,
      num_heads: NUM_HEADS,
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
