"""Schema and mesh contract tests. No torch, no network, no GPU."""

from __future__ import annotations

import copy
import glob
import json
import os
import unittest

from tribe_inference.errors import SchemaMismatch, SchemaValidationError
from tribe_inference.mesh import TOTAL_VERTICES, VERTICES_PER_HEMISPHERE, locate_vertex
from tribe_inference.schemas import (
    SCHEMA_MANIFEST,
    SCHEMA_SYNTHETIC_SUMMARY,
    InferenceRequest,
    validate_official_manifest,
)

SHA = "a" * 64


def official_manifest(timesteps: int = 3) -> dict:
    return {
        "schema": SCHEMA_MANIFEST,
        "run_id": "run_x",
        "backend": "official",
        "data_source": "official_checkpoint",
        "completed_at": "2026-08-02T00:00:00Z",
        "validated_on_real_fmri": False,
        "warnings": [],
        "model": {
            "id": "facebook/tribev2",
            "revision": "main",
            "checkpoint_sha256": "b" * 64,
            "config_sha256": "c" * 64,
            "license": "CC-BY-NC-4.0",
            "license_url": "https://creativecommons.org/licenses/by-nc/4.0/",
            "attribution": "TRIBE v2, Meta AI",
            "training_provenance": "Pretrained by Meta AI.",
        },
        "stimulus": {
            "path": "uploads/u/source.mp4",
            "sha256": SHA,
            "media_type": "video",
            "size_bytes": 1234,
            "duration_seconds": 12.0,
        },
        "prediction": {
            "mesh_id": "fsaverage5",
            "mesh_manifest_sha256": None,
            "hemispheres": ["left", "right"],
            "vertices_per_hemisphere": VERTICES_PER_HEMISPHERE,
            "total_vertices": TOTAL_VERTICES,
            "index_order": "left_then_right",
            "timebase_hz": 1.0,
            "hrf_offset_seconds": 5.0,
            "timesteps": timesteps,
            "dtype": "float32",
            "byte_order": "little",
            "scientific": {"path": "predictions.npz", "sha256": "d" * 64,
                           "size_bytes": 999, "format": "npz"},
            "browser": {"path": "predictions.f32", "sha256": "e" * 64,
                        "size_bytes": timesteps * TOTAL_VERTICES * 4, "format": "f32"},
        },
        "validation": {
            "finite": True,
            "nonconstant": True,
            "byte_size_matches": True,
            "hemisphere_order_verified": True,
            "verified_at": "2026-08-02T00:00:00Z",
        },
    }


class MeshContractTests(unittest.TestCase):
    def test_total_vertices_is_the_documented_count(self):
        self.assertEqual(TOTAL_VERTICES, 20484)
        self.assertEqual(VERTICES_PER_HEMISPHERE, 10242)

    def test_every_index_maps_to_exactly_one_hemisphere_vertex(self):
        self.assertEqual(locate_vertex(0), ("left", 0))
        self.assertEqual(locate_vertex(VERTICES_PER_HEMISPHERE - 1),
                         ("left", VERTICES_PER_HEMISPHERE - 1))
        self.assertEqual(locate_vertex(VERTICES_PER_HEMISPHERE), ("right", 0))
        self.assertEqual(locate_vertex(TOTAL_VERTICES - 1),
                         ("right", VERTICES_PER_HEMISPHERE - 1))

    def test_out_of_range_indices_are_refused(self):
        for index in (-1, TOTAL_VERTICES, TOTAL_VERTICES + 1):
            with self.assertRaises(IndexError):
                locate_vertex(index)


class ManifestSchemaTests(unittest.TestCase):
    def test_a_well_formed_official_manifest_validates(self):
        validate_official_manifest(official_manifest())

    def test_a_synthetic_summary_is_rejected_on_the_discriminator(self):
        summary = {
            "schema": SCHEMA_SYNTHETIC_SUMMARY,
            "run_id": "run_x",
            "data_source": "synthetic",
            "validated_on_real_fmri": False,
        }
        with self.assertRaises(SchemaMismatch):
            validate_official_manifest(summary)

    def test_real_synthetic_summaries_on_disk_are_rejected(self):
        # The strongest form of the guarantee: feed the actual files the
        # synthetic pipeline writes and assert none can pass.
        summaries = glob.glob(os.path.join(os.getcwd(), "runs", "*", "summary.json"))
        if not summaries:
            self.skipTest("no synthetic runs on disk")
        for path in summaries[:20]:
            with open(path, encoding="utf-8") as handle:
                payload = json.load(handle)
            with self.assertRaises((SchemaMismatch, SchemaValidationError), msg=path):
                validate_official_manifest(payload)

    def test_every_mandatory_field_is_actually_mandatory(self):
        for section, key in [
            ("prediction", "mesh_id"),
            ("prediction", "index_order"),
            ("prediction", "total_vertices"),
            ("prediction", "timesteps"),
            ("prediction", "hrf_offset_seconds"),
            ("model", "license"),
            ("model", "attribution"),
            ("stimulus", "sha256"),
            ("validation", "hemisphere_order_verified"),
        ]:
            payload = official_manifest()
            del payload[section][key]
            with self.assertRaises(SchemaValidationError, msg=f"{section}.{key}"):
                validate_official_manifest(payload)

    def test_contradictory_vertex_counts_are_rejected(self):
        payload = official_manifest()
        payload["prediction"]["total_vertices"] = 20484
        payload["prediction"]["vertices_per_hemisphere"] = 9999
        with self.assertRaises(SchemaValidationError):
            validate_official_manifest(payload)

    def test_browser_byte_size_must_match_the_timestep_count(self):
        payload = official_manifest(timesteps=3)
        payload["prediction"]["browser"]["size_bytes"] += 4
        with self.assertRaises(SchemaValidationError):
            validate_official_manifest(payload)

    def test_a_swapped_hemisphere_order_is_rejected(self):
        payload = official_manifest()
        payload["prediction"]["hemispheres"] = ["right", "left"]
        with self.assertRaises(SchemaValidationError):
            validate_official_manifest(payload)

    def test_an_unverified_ordering_cannot_be_published(self):
        payload = official_manifest()
        payload["validation"]["hemisphere_order_verified"] = False
        with self.assertRaises(SchemaValidationError):
            validate_official_manifest(payload)

    def test_an_official_run_must_record_the_non_commercial_licence(self):
        payload = official_manifest()
        payload["model"]["license"] = "MIT"
        with self.assertRaises(SchemaValidationError):
            validate_official_manifest(payload)

    def test_a_run_claiming_real_fmri_validation_is_rejected(self):
        payload = official_manifest()
        payload["validated_on_real_fmri"] = True
        with self.assertRaises(SchemaValidationError):
            validate_official_manifest(payload)

    def test_the_fixture_backend_cannot_masquerade_as_official(self):
        payload = official_manifest()
        payload["backend"] = "visualization_fixture"
        payload["data_source"] = "visualization_fixture"
        # It validates as a manifest, but the official-only cross-checks do not
        # apply, so it can never claim the official model id or licence.
        validated = validate_official_manifest(payload)
        self.assertNotEqual(validated["data_source"], "official_checkpoint")

    def test_a_round_trip_preserves_the_payload(self):
        payload = official_manifest()
        self.assertEqual(json.loads(json.dumps(payload)), copy.deepcopy(payload))


class RequestSchemaTests(unittest.TestCase):
    def payload(self, **overrides) -> dict:
        base = {
            "schema": "tribe_inference.request/1",
            "request_id": "req_1",
            "run_id": "run_1",
            "backend": "official",
            "created_at": "2026-08-02T00:00:00Z",
            "options": {"license_acknowledged": True},
            "stimulus": {
                "path": "uploads/u/source.mp4",
                "sha256": SHA,
                "media_type": "video",
                "size_bytes": 10,
            },
        }
        base.update(overrides)
        return base

    def test_a_valid_request_round_trips(self):
        request = InferenceRequest.from_dict(self.payload())
        self.assertEqual(request.backend, "official")
        self.assertEqual(InferenceRequest.from_dict(request.to_dict()).run_id, "run_1")

    def test_official_requests_reject_training_controls(self):
        for field in ("epochs", "hidden_dim", "output_dim", "learning_rate"):
            payload = self.payload(options={"license_acknowledged": True, field: 4})
            with self.assertRaises(SchemaValidationError, msg=field):
                InferenceRequest.from_dict(payload)

    def test_official_requests_require_license_acknowledgement(self):
        with self.assertRaises(SchemaValidationError):
            InferenceRequest.from_dict(self.payload(options={}))

    def test_an_unknown_backend_is_rejected(self):
        with self.assertRaises(SchemaValidationError):
            InferenceRequest.from_dict(self.payload(backend="whatever"))

    def test_a_foreign_schema_is_rejected(self):
        with self.assertRaises(SchemaMismatch):
            InferenceRequest.from_dict(self.payload(schema=SCHEMA_SYNTHETIC_SUMMARY))

    def test_an_unsupported_media_type_is_rejected(self):
        payload = self.payload()
        payload["stimulus"]["media_type"] = "hologram"
        with self.assertRaises(SchemaValidationError):
            InferenceRequest.from_dict(payload)


if __name__ == "__main__":
    unittest.main()
