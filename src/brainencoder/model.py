from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def _hidden_splits(hidden_dim: int, count: int) -> list[int]:
    base = hidden_dim // count
    remainder = hidden_dim % count
    return [base + (1 if idx < remainder else 0) for idx in range(count)]


@dataclass
class LayerAggregator:
    mode: str = "mean"

    def forward(self, values: np.ndarray) -> np.ndarray:
        if values.ndim != 4:
            raise ValueError("LayerAggregator expects [B,L,D,T].")
        if self.mode == "mean":
            return values.mean(axis=1).transpose(0, 2, 1)
        if self.mode == "concat":
            batch, layers, dim, steps = values.shape
            return values.transpose(0, 3, 1, 2).reshape(batch, steps, layers * dim)
        raise ValueError(f"Unsupported layer aggregation mode: {self.mode}")


class ModalityProjector:
    def __init__(self, input_dim: int, output_dim: int, rng: np.random.Generator):
        scale = 1.0 / np.sqrt(max(input_dim, 1))
        self.weight = rng.normal(0.0, scale, size=(input_dim, output_dim)).astype(np.float32)
        self.bias = np.zeros((output_dim,), dtype=np.float32)

    def forward(self, values: np.ndarray) -> np.ndarray:
        return np.tanh(values @ self.weight + self.bias)


class TemporalFusionTransformer:
    """A compact fixed temporal mixer with a Transformer-like residual shape.

    The MVP trains only the subject head so the synthetic smoke test runs quickly
    on CPU. This class keeps the temporal integration boundary explicit for a
    future Torch attention implementation.
    """

    def __init__(self, hidden_dim: int, depth: int, rng: np.random.Generator):
        self.hidden_dim = hidden_dim
        self.depth = depth
        eye = np.eye(hidden_dim, dtype=np.float32)
        self.weights = [
            (eye + rng.normal(0.0, 0.01, size=(hidden_dim, hidden_dim))).astype(np.float32)
            for _ in range(depth)
        ]

    def forward(self, values: np.ndarray) -> np.ndarray:
        output = values.astype(np.float32)
        for weight in self.weights:
            prev = np.concatenate([output[:, :1, :], output[:, :-1, :]], axis=1)
            nxt = np.concatenate([output[:, 1:, :], output[:, -1:, :]], axis=1)
            mixed = 0.6 * output + 0.2 * prev + 0.2 * nxt
            output = np.tanh(mixed @ weight)
        return output


class HrfAligner:
    def __init__(self, feature_hz: float, target_hz: float, offset_seconds: float):
        self.feature_hz = feature_hz
        self.target_hz = target_hz
        self.offset_seconds = offset_seconds

    def forward(self, values: np.ndarray, target_steps: int) -> np.ndarray:
        feature_steps = values.shape[1]
        target_times = np.arange(target_steps, dtype=np.float32) / self.target_hz
        feature_indices = np.rint((target_times + self.offset_seconds) * self.feature_hz)
        feature_indices = np.clip(feature_indices.astype(np.int64), 0, feature_steps - 1)
        return values[:, feature_indices, :]


class SubjectRegressionHead:
    def __init__(
        self,
        hidden_dim: int,
        output_dim: int,
        num_subjects: int,
        rng: np.random.Generator,
        scale: float = 0.0,
    ):
        self.weight = rng.normal(
            0.0, scale, size=(num_subjects, hidden_dim, output_dim)
        ).astype(np.float32)
        self.bias = np.zeros((num_subjects, output_dim), dtype=np.float32)

    def forward(self, hidden: np.ndarray, subject_ids: np.ndarray) -> np.ndarray:
        batch, steps, _ = hidden.shape
        output_dim = self.bias.shape[1]
        out = np.zeros((batch, steps, output_dim), dtype=np.float32)
        for row in range(batch):
            subject = int(subject_ids[row])
            out[row] = hidden[row] @ self.weight[subject] + self.bias[subject]
        return out

    def update(
        self,
        hidden: np.ndarray,
        subject_ids: np.ndarray,
        predictions_bto: np.ndarray,
        targets_bot: np.ndarray,
        learning_rate: float,
    ) -> None:
        targets_bto = targets_bot.transpose(0, 2, 1)
        error = predictions_bto - targets_bto
        normalizer = max(np.prod(error.shape), 1)
        grad_output = (2.0 / normalizer) * error
        for subject in np.unique(subject_ids):
            mask = subject_ids == subject
            hidden_s = hidden[mask].reshape(-1, hidden.shape[-1])
            grad_s = grad_output[mask].reshape(-1, grad_output.shape[-1])
            grad_w = hidden_s.T @ grad_s
            grad_b = grad_s.sum(axis=0)
            self.weight[int(subject)] -= learning_rate * grad_w.astype(np.float32)
            self.bias[int(subject)] -= learning_rate * grad_b.astype(np.float32)


class BrainEncoderModel:
    def __init__(self, config: dict[str, Any], seed_offset: int = 0, head_scale: float = 0.0):
        self.config = config
        model_cfg = config["model"]
        synth_cfg = config["synthetic"]
        self.modalities = list(model_cfg["modalities"])
        self.hidden_dim = int(model_cfg["hidden_dim"])
        rng = np.random.default_rng(int(config["seed"]) + seed_offset)
        splits = _hidden_splits(self.hidden_dim, len(self.modalities))
        self.aggregator = LayerAggregator("mean")
        self.projectors: dict[str, ModalityProjector] = {}
        for modality, out_dim in zip(self.modalities, splits):
            in_dim = int(synth_cfg["feature_dims"][modality])
            self.projectors[modality] = ModalityProjector(in_dim, out_dim, rng)
        self.fusion = TemporalFusionTransformer(
            self.hidden_dim, int(model_cfg["depth"]), rng
        )
        self.hrf = HrfAligner(
            float(model_cfg["feature_hz"]),
            float(model_cfg["target_hz"]),
            float(model_cfg["hrf_offset_seconds"]),
        )
        self.head = SubjectRegressionHead(
            self.hidden_dim,
            int(model_cfg["output_dim"]),
            int(model_cfg["num_subjects"]),
            rng,
            scale=head_scale,
        )

    def encode(self, features: dict[str, np.ndarray]) -> np.ndarray:
        projected = []
        for modality in self.modalities:
            if modality not in features:
                raise ValueError(f"Missing modality: {modality}")
            aggregated = self.aggregator.forward(features[modality])
            projected.append(self.projectors[modality].forward(aggregated))
        hidden = np.concatenate(projected, axis=-1)
        if hidden.shape[-1] != self.hidden_dim:
            raise ValueError("Projected hidden dimension mismatch.")
        return self.fusion.forward(hidden)

    def forward(
        self,
        features: dict[str, np.ndarray],
        subject_ids: np.ndarray,
        target_steps: int,
        return_hidden: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        hidden = self.hrf.forward(self.encode(features), target_steps)
        predictions_bto = self.head.forward(hidden, subject_ids)
        predictions_bot = predictions_bto.transpose(0, 2, 1)
        if return_hidden:
            return predictions_bot, hidden
        return predictions_bot

    def train_head_batch(
        self,
        features: dict[str, np.ndarray],
        subject_ids: np.ndarray,
        targets: np.ndarray,
        learning_rate: float,
    ) -> np.ndarray:
        predictions, hidden = self.forward(
            features, subject_ids, targets.shape[-1], return_hidden=True
        )
        self.head.update(
            hidden,
            subject_ids,
            predictions.transpose(0, 2, 1),
            targets,
            learning_rate,
        )
        return predictions

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            "head_weight": self.head.weight,
            "head_bias": self.head.bias,
        }

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        self.head.weight[...] = state["head_weight"]
        self.head.bias[...] = state["head_bias"]
