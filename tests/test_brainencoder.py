from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from brainencoder.config import ConfigError, load_config, validate_config
from brainencoder.data import first_batch_hash, make_synthetic_split
from brainencoder.metrics import pearson
from brainencoder.model import BrainEncoderModel, HrfAligner
from brainencoder.training import train_from_config


ROOT = Path(__file__).resolve().parents[1]


class BrainEncoderTests(unittest.TestCase):
    def base_config(self):
        return load_config(ROOT / "configs" / "synthetic.yaml")

    def test_config_validation(self):
        cfg = self.base_config()
        self.assertEqual(cfg["model"]["modalities"], ["text", "audio", "video"])
        bad = copy.deepcopy(cfg)
        bad["model"]["output_dim"] = 0
        with self.assertRaises(ConfigError):
            validate_config(bad)

    def test_synthetic_data_is_deterministic(self):
        cfg = self.base_config()
        teacher = BrainEncoderModel(cfg, seed_offset=9000, head_scale=0.08)
        split_a = make_synthetic_split(cfg, "train", teacher)
        split_b = make_synthetic_split(cfg, "train", teacher)
        self.assertEqual(first_batch_hash(split_a), first_batch_hash(split_b))

    def test_model_shapes(self):
        cfg = self.base_config()
        teacher = BrainEncoderModel(cfg, seed_offset=9000, head_scale=0.08)
        split = make_synthetic_split(cfg, "val", teacher)
        model = BrainEncoderModel(cfg, seed_offset=100, head_scale=0.0)
        preds = model.forward(split.features, split.subject_ids, split.targets.shape[-1])
        self.assertEqual(preds.shape, split.targets.shape)

    def test_hrf_alignment(self):
        values = np.arange(1 * 6 * 2, dtype=np.float32).reshape(1, 6, 2)
        aligned = HrfAligner(feature_hz=2.0, target_hz=1.0, offset_seconds=1.0).forward(
            values, target_steps=3
        )
        self.assertEqual(aligned.shape, (1, 3, 2))
        np.testing.assert_array_equal(aligned[0, 0], values[0, 2])

    def test_pearson_fixture(self):
        self.assertAlmostEqual(
            pearson(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])), 1.0
        )

    def test_training_smoke_writes_artifacts_and_learns(self):
        cfg = self.base_config()
        cfg["training"]["epochs"] = 8
        cfg["synthetic"]["num_train_samples"] = 18
        cfg["synthetic"]["num_val_samples"] = 6
        cfg["model"]["output_dim"] = 24
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg["artifacts"]["runs_dir"] = str(tmp_path / "runs")
            config_path = tmp_path / "config.json"
            config_path.write_text(json.dumps(cfg), encoding="utf-8")
            run_dir = train_from_config(config_path)
            self.assertTrue((run_dir / "summary.json").exists())
            self.assertTrue((run_dir / "metrics.jsonl").exists())
            self.assertTrue((run_dir / "checkpoints" / "final.pt").exists())
            self.assertTrue((run_dir / "predictions" / "synthetic_eval.npz").exists())
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["data_source"], "synthetic")
            self.assertFalse(summary["validated_on_real_fmri"])
            initial = summary["metrics"]["initial_val_mse"]
            final = summary["metrics"]["final_val_mse"]
            self.assertLess(final, initial)


if __name__ == "__main__":
    unittest.main()
