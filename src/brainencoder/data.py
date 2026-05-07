from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .model import BrainEncoderModel


@dataclass
class SyntheticSplit:
    features: dict[str, np.ndarray]
    subject_ids: np.ndarray
    targets: np.ndarray

    @property
    def sample_count(self) -> int:
        return int(self.subject_ids.shape[0])

    def batches(self, batch_size: int, shuffle_seed: int):
        indices = np.arange(self.sample_count)
        rng = np.random.default_rng(shuffle_seed)
        rng.shuffle(indices)
        for start in range(0, self.sample_count, batch_size):
            batch_idx = indices[start : start + batch_size]
            yield (
                {key: value[batch_idx] for key, value in self.features.items()},
                self.subject_ids[batch_idx],
                self.targets[batch_idx],
            )


def upload_seed(config: dict[str, Any]) -> int:
    uri = str(config["synthetic"].get("upload_metadata_uri") or "")
    if not uri:
        return 0
    path = Path(uri)
    if path.exists():
        payload = path.read_bytes()
    else:
        payload = uri.encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return int(digest[:8], 16)


def first_batch_hash(split: SyntheticSplit) -> str:
    hasher = hashlib.sha256()
    for modality in sorted(split.features):
        hasher.update(split.features[modality][:1].tobytes())
    hasher.update(split.subject_ids[:1].tobytes())
    hasher.update(split.targets[:1].tobytes())
    return hasher.hexdigest()[:16]


def make_synthetic_split(
    config: dict[str, Any],
    split: str,
    teacher: BrainEncoderModel,
) -> SyntheticSplit:
    synth = config["synthetic"]
    model_cfg = config["model"]
    sample_count = int(
        synth["num_train_samples"] if split == "train" else synth["num_val_samples"]
    )
    feature_steps = int(round(float(synth["segment_seconds"]) * float(synth["feature_hz"])))
    target_steps = int(round(float(synth["segment_seconds"]) * float(synth["target_hz"])))
    seed = int(config["seed"]) + upload_seed(config) + (101 if split == "train" else 202)
    rng = np.random.default_rng(seed)

    features: dict[str, np.ndarray] = {}
    upload_offset = (upload_seed(config) % 997) / 9970.0
    for modality in model_cfg["modalities"]:
        layers = int(synth["num_layers"][modality])
        dim = int(synth["feature_dims"][modality])
        values = rng.normal(0.0, 1.0, size=(sample_count, layers, dim, feature_steps))
        time = np.linspace(0.0, 1.0, feature_steps, dtype=np.float32)
        values += upload_offset + time.reshape(1, 1, 1, -1)
        features[modality] = values.astype(np.float32)

    subject_ids = rng.integers(
        0, int(model_cfg["num_subjects"]), size=(sample_count,), dtype=np.int64
    )
    targets = teacher.forward(features, subject_ids, target_steps)
    noise_std = float(synth["noise_std"])
    if noise_std:
        targets = targets + rng.normal(0.0, noise_std, size=targets.shape).astype(np.float32)
    return SyntheticSplit(features, subject_ids, targets.astype(np.float32))
