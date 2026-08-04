"""Worker, backends, and readiness. Runs with no torch, no network, no GPU."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest

import numpy as np

from tribe_inference import backends
from tribe_inference.backends.base import BackendResult
from tribe_inference.backends.fixture import build_fixture
from tribe_inference.errors import (
    BackendUnavailable,
    InferenceError,
    ModelAccessDenied,
    OrderingUnverified,
    PredictionInvalid,
    sanitize,
)
from tribe_inference.mesh import TOTAL_VERTICES, VERTICES_PER_HEMISPHERE
from tribe_inference.queue import DONE, FAILED, JobQueue
from tribe_inference.readiness import check_readiness
from tribe_inference.schemas import (
    InferenceRequest,
    ModelProvenance,
    StimulusRef,
    validate_official_manifest,
)
from tribe_inference.worker import process_request, run_worker

SHA = "f" * 64


def make_request(run_id: str = "run_1", backend: str = "visualization_fixture", **options) -> InferenceRequest:
    return InferenceRequest(
        request_id=f"req_{run_id}",
        run_id=run_id,
        backend=backend,
        stimulus=StimulusRef(
            path="uploads/u/source.mp4", sha256=SHA, media_type="video", size_bytes=10
        ),
        created_at="2026-08-02T00:00:00Z",
        options=options or {},
    )


class FakeOfficialBackend:
    """Stands in for the real adapter: same contract, deterministic output."""

    name = "official"

    def __init__(self, *, timesteps=5, ordering_verified=True, array=None, raises=None):
        self.timesteps = timesteps
        self.ordering_verified = ordering_verified
        self.array = array
        self.raises = raises

    def run(self, request, run_dir, progress):
        if self.raises is not None:
            raise self.raises
        progress("predicting", 0.5, "Predicting")
        if self.array is not None:
            array = self.array
        else:
            base = np.linspace(0, 1, TOTAL_VERTICES, dtype=np.float32)
            array = np.stack([base * (step + 1) for step in range(self.timesteps)])
        return BackendResult(
            predictions=array,
            model=ModelProvenance(
                id="facebook/tribev2",
                revision="main",
                checkpoint_sha256="b" * 64,
                config_sha256="c" * 64,
                license="CC-BY-NC-4.0",
                license_url="https://creativecommons.org/licenses/by-nc/4.0/",
                attribution="TRIBE v2, Meta AI",
                training_provenance="Pretrained by Meta AI.",
            ),
            data_source="official_checkpoint",
            hemisphere_order_verified=self.ordering_verified,
        )


class FixtureBackendTests(unittest.TestCase):
    def test_the_fixture_has_the_documented_shape(self):
        array = build_fixture(12)
        self.assertEqual(array.shape, (12, TOTAL_VERTICES))
        self.assertTrue(np.isfinite(array).all())

    def test_the_fixture_is_deterministic(self):
        np.testing.assert_array_equal(build_fixture(9), build_fixture(9))

    def test_nonidentical_timesteps_actually_differ(self):
        array = build_fixture(12)
        self.assertFalse(np.array_equal(array[0], array[3]))

    def test_left_only_lights_only_the_left_hemisphere(self):
        # The offline proof of the index-order contract: if the renderer shows
        # anything on the right for this input, its slicing is wrong.
        array = build_fixture(10, left_only=True)
        self.assertGreater(float(np.abs(array[:, :VERTICES_PER_HEMISPHERE]).max()), 0.1)
        self.assertEqual(float(np.abs(array[:, VERTICES_PER_HEMISPHERE:]).max()), 0.0)

    def test_the_default_fixture_uses_both_hemispheres(self):
        array = build_fixture(10)
        self.assertGreater(float(np.abs(array[:, :VERTICES_PER_HEMISPHERE]).max()), 0.1)
        self.assertGreater(float(np.abs(array[:, VERTICES_PER_HEMISPHERE:]).max()), 0.1)


class BackendRegistryTests(unittest.TestCase):
    def test_known_backends_resolve(self):
        for name in ("synthetic", "official", "visualization_fixture"):
            self.assertEqual(backends.get_backend(name).name, name)

    def test_an_unknown_backend_is_refused(self):
        with self.assertRaises(InferenceError):
            backends.get_backend("nope")

    def test_importing_the_package_does_not_import_torch(self):
        # The synthetic and fixture paths must stay usable on a NumPy-only host.
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("tribev2", sys.modules)

    def test_the_synthetic_backend_refuses_to_produce_cortical_output(self):
        with self.assertRaises(BackendUnavailable):
            backends.get_backend("synthetic").run(make_request(backend="synthetic"), ".", lambda *a: None)


class ProcessRequestTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.run_dir = os.path.join(self.directory.name, "run_1")
        backends._OVERRIDES.clear()

    def tearDown(self):
        backends._OVERRIDES.clear()
        self.directory.cleanup()

    def test_a_fixture_run_publishes_a_valid_manifest(self):
        manifest = process_request(make_request(), self.run_dir)
        validate_official_manifest(manifest)

        self.assertEqual(manifest["backend"], "visualization_fixture")
        self.assertTrue(os.path.exists(os.path.join(self.run_dir, "predictions.f32")))
        self.assertTrue(os.path.exists(os.path.join(self.run_dir, "predictions.npz")))
        self.assertTrue(os.path.exists(os.path.join(self.run_dir, "manifest.json")))
        # Nothing is left behind in staging.
        self.assertFalse(os.path.exists(os.path.join(self.run_dir, ".staging")))

    def test_the_manifest_records_the_exact_artifact_bytes(self):
        manifest = process_request(make_request(timesteps=7), self.run_dir)
        browser = manifest["prediction"]["browser"]
        on_disk = os.path.getsize(os.path.join(self.run_dir, browser["path"]))
        self.assertEqual(browser["size_bytes"], on_disk)
        self.assertEqual(on_disk, 7 * TOTAL_VERTICES * 4)

    def test_progress_events_are_appended_as_jsonl(self):
        process_request(make_request(), self.run_dir)
        with open(os.path.join(self.run_dir, "progress.jsonl"), encoding="utf-8") as handle:
            events = [json.loads(line) for line in handle if line.strip()]
        stages = [event["stage"] for event in events]
        self.assertEqual(stages[0], "claimed")
        self.assertEqual(stages[-1], "completed")
        self.assertEqual([event["sequence"] for event in events], list(range(len(events))))

    def test_republishing_is_idempotent(self):
        first = process_request(make_request(), self.run_dir)
        second = process_request(make_request(), self.run_dir)
        self.assertEqual(first, second)

    def test_the_same_input_produces_byte_identical_artifacts(self):
        digests = []
        for index in range(2):
            run_dir = os.path.join(self.directory.name, f"repeat_{index}")
            manifest = process_request(make_request(run_id=f"run_{index}"), run_dir)
            digests.append(manifest["prediction"]["browser"]["sha256"])
        self.assertEqual(digests[0], digests[1])

    def test_a_fake_official_run_publishes_and_validates(self):
        backends.register_backend("official", FakeOfficialBackend(timesteps=4))
        request = make_request(backend="official", license_acknowledged=True)
        manifest = process_request(request, self.run_dir)

        validate_official_manifest(manifest)
        self.assertEqual(manifest["data_source"], "official_checkpoint")
        self.assertEqual(manifest["model"]["license"], "CC-BY-NC-4.0")
        self.assertEqual(manifest["prediction"]["timesteps"], 4)

    def test_unverified_ordering_blocks_publication(self):
        # The stop condition: a mirrored brain map looks entirely plausible,
        # so an unproven ordering must not reach disk at all.
        backends.register_backend("official", FakeOfficialBackend(ordering_verified=False))
        request = make_request(backend="official", license_acknowledged=True)

        with self.assertRaises(OrderingUnverified):
            process_request(request, self.run_dir)
        self.assertFalse(os.path.exists(os.path.join(self.run_dir, "manifest.json")))

    def test_a_failed_run_publishes_nothing(self):
        bad = np.full((3, TOTAL_VERTICES), 0.25, dtype=np.float32)
        backends.register_backend("official", FakeOfficialBackend(array=bad))
        request = make_request(backend="official", license_acknowledged=True)

        with self.assertRaises(PredictionInvalid):
            process_request(request, self.run_dir)

        for name in ("manifest.json", "predictions.f32", "predictions.npz"):
            self.assertFalse(os.path.exists(os.path.join(self.run_dir, name)), name)

    def test_a_wrong_shape_from_the_backend_is_refused(self):
        backends.register_backend(
            "official", FakeOfficialBackend(array=np.zeros((3, 64), dtype=np.float32))
        )
        with self.assertRaises(PredictionInvalid):
            process_request(make_request(backend="official", license_acknowledged=True), self.run_dir)

    def test_a_backend_failure_is_recorded_in_progress(self):
        backends.register_backend(
            "official", FakeOfficialBackend(raises=ModelAccessDenied("gated"))
        )
        with self.assertRaises(ModelAccessDenied):
            process_request(make_request(backend="official", license_acknowledged=True), self.run_dir)

        with open(os.path.join(self.run_dir, "progress.jsonl"), encoding="utf-8") as handle:
            events = [json.loads(line) for line in handle if line.strip()]
        self.assertEqual(events[-1]["stage"], "failed")
        self.assertEqual(events[-1]["error"]["code"], "model_access_denied")


class WorkerLoopTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.queue_root = os.path.join(self.directory.name, "queue")
        self.runs_root = os.path.join(self.directory.name, "runs")
        backends._OVERRIDES.clear()

    def tearDown(self):
        backends._OVERRIDES.clear()
        self.directory.cleanup()

    def test_a_queued_request_is_processed_and_marked_done(self):
        queue = JobQueue(self.queue_root)
        queue.enqueue("run_1", make_request().to_dict())

        processed = run_worker(self.queue_root, self.runs_root, "w1", once=True)

        self.assertEqual(processed, 1)
        self.assertEqual(queue.counts()[DONE], 1)
        self.assertTrue(os.path.exists(os.path.join(self.runs_root, "run_1", "manifest.json")))

    def test_a_failing_request_is_marked_failed_not_done(self):
        backends.register_backend("official", FakeOfficialBackend(ordering_verified=False))
        queue = JobQueue(self.queue_root)
        queue.enqueue(
            "run_bad",
            make_request(run_id="run_bad", backend="official", license_acknowledged=True).to_dict(),
        )

        run_worker(self.queue_root, self.runs_root, "w1", once=True)

        counts = queue.counts()
        self.assertEqual(counts[FAILED], 1)
        self.assertEqual(counts[DONE], 0)

    def test_a_restart_recovers_work_abandoned_by_a_lost_worker(self):
        queue = JobQueue(self.queue_root)
        queue.enqueue("run_1", make_request().to_dict())
        queue.claim("ghost")  # never heartbeats
        self.assertEqual(queue.counts()["claimed"], 1)

        processed = run_worker(self.queue_root, self.runs_root, "w2", once=True)

        self.assertEqual(processed, 1)
        self.assertEqual(queue.counts()[DONE], 1)

    def test_an_empty_queue_processes_nothing(self):
        JobQueue(self.queue_root)
        self.assertEqual(run_worker(self.queue_root, self.runs_root, "w1", once=True), 0)


class OfficialAdapterTests(unittest.TestCase):
    """Error mapping, exercised with a fake tribev2 module."""

    def tearDown(self):
        sys.modules.pop("tribev2", None)

    def stimulus_request(self, directory: str) -> InferenceRequest:
        path = os.path.join(directory, "s.mp4")
        with open(path, "wb") as handle:
            handle.write(b"x")
        return InferenceRequest(
            request_id="r", run_id="run_1", backend="official",
            stimulus=StimulusRef(path=path, sha256=SHA, media_type="video", size_bytes=1),
            created_at="2026-08-02T00:00:00Z",
            options={"license_acknowledged": True},
        )

    def test_a_missing_package_reports_backend_unavailable(self):
        from tribe_inference.backends.official import OfficialBackend

        sys.modules.pop("tribev2", None)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(BackendUnavailable) as caught:
                OfficialBackend().run(self.stimulus_request(directory), directory, lambda *a: None)
        self.assertIn("envs/official", caught.exception.remediation)

    def test_a_missing_stimulus_file_is_refused_before_any_import(self):
        from tribe_inference.backends.official import OfficialBackend

        from tribe_inference.errors import UnsupportedMedia

        with self.assertRaises(UnsupportedMedia):
            OfficialBackend().run(
                make_request(backend="official", license_acknowledged=True),
                ".",
                lambda *a: None,
            )

    def test_gated_access_maps_to_model_access_denied(self):
        from tribe_inference.backends.official import OfficialBackend

        module = types.ModuleType("tribev2")

        class Model:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                raise RuntimeError("403 Forbidden: gated repo")

        module.TribeModel = Model  # type: ignore[attr-defined]
        sys.modules["tribev2"] = module

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ModelAccessDenied):
                OfficialBackend().run(self.stimulus_request(directory), directory, lambda *a: None)

    def test_index_order_is_unverified_unless_the_config_declares_it(self):
        from tribe_inference.backends.official import verify_index_order

        self.assertFalse(verify_index_order(None))
        self.assertFalse(verify_index_order({}))
        # A matching vertex count is explicitly not evidence of ordering.
        self.assertFalse(verify_index_order({"total_vertices": TOTAL_VERTICES}))
        self.assertFalse(verify_index_order({"hemisphere_order": ["right", "left"]}))

        self.assertTrue(verify_index_order({"hemisphere_order": ["left", "right"]}))
        self.assertTrue(verify_index_order({"index_order": "left_then_right"}))

    def test_sanitize_removes_tokens_and_host_paths(self):
        text = f"failed at {os.getcwd()}/cache with token hf_abcdef1234567890"
        cleaned = sanitize(text)
        self.assertNotIn(os.getcwd(), cleaned)
        self.assertNotIn("hf_abcdef1234567890", cleaned)
        self.assertIn("<redacted>", cleaned)

    def test_sanitize_removes_secret_valued_environment_variables(self):
        os.environ["TEST_FAKE_API_TOKEN"] = "supersecretvalue123"
        try:
            self.assertNotIn("supersecretvalue123", sanitize("used supersecretvalue123 here"))
        finally:
            del os.environ["TEST_FAKE_API_TOKEN"]


class ReadinessTests(unittest.TestCase):
    def test_offline_backends_are_ready(self):
        for backend in ("synthetic", "visualization_fixture"):
            self.assertTrue(check_readiness(backend).ready, backend)

    def test_the_official_backend_is_not_ready_on_this_host(self):
        result = check_readiness("official")
        self.assertFalse(result.ready)

    def test_every_documented_check_is_reported_for_the_official_backend(self):
        from tribe_inference.schemas import READINESS_CHECKS

        names = {check.name for check in check_readiness("official").checks}
        self.assertEqual(names, set(READINESS_CHECKS))

    def test_python_314_is_reported_as_unsupported(self):
        # tribev2 needs 3.11 or 3.12; this host runs 3.14.
        checks = {check.name: check for check in check_readiness("official").checks}
        version = checks["python_version"]
        if sys.version_info[:2] in ((3, 11), (3, 12)):
            self.assertEqual(version.status, "ok")
        else:
            self.assertEqual(version.status, "unsupported")
            self.assertTrue(version.remediation)

    def test_a_failing_check_carries_a_remediation(self):
        for check in check_readiness("official").checks:
            if not check.ok:
                self.assertTrue(check.remediation, f"{check.name} has no remediation")

    def test_the_report_serializes(self):
        payload = check_readiness("official").to_dict()
        self.assertIn("checks", payload)
        self.assertIs(payload["ready"], False)
        json.dumps(payload)


if __name__ == "__main__":
    unittest.main()
