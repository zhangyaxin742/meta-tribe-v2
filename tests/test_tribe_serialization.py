"""Prediction serialization and the output contract."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

from tribe_inference.errors import PredictionInvalid
from tribe_inference.mesh import TOTAL_VERTICES
from tribe_inference.serialization import (
    expected_browser_bytes,
    read_browser_timestep,
    timestep_byte_range,
    validate_prediction_array,
    write_browser_predictions,
    write_scientific_predictions,
)


def good(timesteps: int = 4) -> np.ndarray:
    rng = np.random.default_rng(11)
    return rng.normal(size=(timesteps, TOTAL_VERTICES)).astype(np.float32)


class ValidationTests(unittest.TestCase):
    def test_a_well_formed_array_passes(self):
        validate_prediction_array(good())

    def test_the_wrong_vertex_count_is_rejected(self):
        with self.assertRaises(PredictionInvalid):
            validate_prediction_array(np.zeros((4, 64), dtype=np.float32))

    def test_a_three_dimensional_array_is_rejected(self):
        # The synthetic pipeline emits [B, O, T]; it must not slip through.
        with self.assertRaises(PredictionInvalid):
            validate_prediction_array(np.zeros((2, 64, 12), dtype=np.float32))

    def test_nan_and_inf_are_rejected(self):
        for bad_value in (np.nan, np.inf, -np.inf):
            array = good()
            array[1, 5] = bad_value
            with self.assertRaises(PredictionInvalid):
                validate_prediction_array(array)

    def test_constant_output_is_rejected(self):
        # A flat array would render as a uniformly coloured brain and look
        # like a successful run.
        with self.assertRaises(PredictionInvalid):
            validate_prediction_array(np.full((4, TOTAL_VERTICES), 0.5, dtype=np.float32))

    def test_zero_timesteps_are_rejected(self):
        with self.assertRaises(PredictionInvalid):
            validate_prediction_array(np.zeros((0, TOTAL_VERTICES), dtype=np.float32))


class ByteLayoutTests(unittest.TestCase):
    def test_the_timestep_stride_matches_the_documented_size(self):
        self.assertEqual(expected_browser_bytes(1), TOTAL_VERTICES * 4)
        self.assertEqual(expected_browser_bytes(53), 53 * TOTAL_VERTICES * 4)

    def test_byte_ranges_are_contiguous_and_non_overlapping(self):
        stride = TOTAL_VERTICES * 4
        previous_end = -1
        for step in range(5):
            start, end = timestep_byte_range(step, 5)
            self.assertEqual(start, previous_end + 1)
            self.assertEqual(end - start + 1, stride)
            previous_end = end

    def test_an_out_of_range_timestep_is_refused(self):
        for step in (-1, 5):
            with self.assertRaises(IndexError):
                timestep_byte_range(step, 5)


class RoundTripTests(unittest.TestCase):
    def test_the_browser_artifact_round_trips_exactly(self):
        array = good(6)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "predictions.f32")
            ref = write_browser_predictions(path, array)

            self.assertEqual(ref.size_bytes, expected_browser_bytes(6))
            self.assertEqual(ref.format, "f32")
            for step in range(6):
                np.testing.assert_array_equal(read_browser_timestep(path, step), array[step])

    def test_the_scientific_artifact_is_compressed_and_round_trips(self):
        array = good(8)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "predictions.npz")
            ref = write_scientific_predictions(path, array)

            with np.load(path) as loaded:
                np.testing.assert_array_equal(loaded["predictions"], array)

            # Compressed, so materially smaller than the raw float32 bytes.
            self.assertLess(ref.size_bytes, expected_browser_bytes(8))

    def test_identical_input_produces_identical_bytes(self):
        array = good(3)
        digests = []
        with tempfile.TemporaryDirectory() as directory:
            for index in range(2):
                path = os.path.join(directory, f"p{index}.f32")
                digests.append(write_browser_predictions(path, array).sha256)
        self.assertEqual(digests[0], digests[1])

    def test_a_truncated_artifact_is_detected(self):
        array = good(3)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "predictions.f32")
            write_browser_predictions(path, array)
            with open(path, "r+b") as handle:
                handle.truncate(os.path.getsize(path) - 7)
            with self.assertRaises(PredictionInvalid):
                read_browser_timestep(path, 0)

    def test_the_artifact_is_little_endian(self):
        array = np.zeros((1, TOTAL_VERTICES), dtype=np.float32)
        array[0, 0] = 1.0
        array[0, 1] = 2.0
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "predictions.f32")
            write_browser_predictions(path, array)
            with open(path, "rb") as handle:
                self.assertEqual(handle.read(4), b"\x00\x00\x80\x3f")


if __name__ == "__main__":
    unittest.main()
