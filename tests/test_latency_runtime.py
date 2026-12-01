"""Opt-in routing and evidence validation without GPU or real model assets."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mona_runtime.assets import sha256
from mona_runtime.engine import StreamSession
from mona_runtime.input_contract import InputContract
from mona_runtime.latency_runtime import POLICY, verify_policy
from mona_runtime.predictive_frontend import PredictiveConfig, preprocess_predictive


class PolicyEngine:
    identity = "mock-not-an-accuracy-measurement"
    window = 16384

    def __init__(self) -> None:
        self.bundle = dict(preprocessing="prepared-v1", input_preprocessing="buffered-extrapolated-v1",
                           frontend=PredictiveConfig().to_dict(), inference_policy=POLICY,
                           hop_samples=64, live_qualified=False)
        self.calls = []

    def decode(self, x: np.ndarray, final: bool = True) -> dict:
        self.calls.append((x.copy(), final))
        return dict(text="FINAL" if final else "PARTIAL", confidence=.9, processing_seconds=0)


class LatencyRuntimeTests(unittest.TestCase):
    def test_partial_and_final_route_and_flush_identical_frontend(self) -> None:
        raw = np.random.default_rng(12).normal(0, 20, (4107, 8))
        engine = PolicyEngine()
        session = StreamSession(engine, InputContract(preprocessing="buffered-extrapolated-v1"))
        events = []
        for start in range(0, len(raw), 50):
            events.extend(session.feed(dict(schema=1, seq=start // 50, start=start,
                                            timestamp=start / 1000, samples=raw[start:start + 50])))
        events.extend(session.finalize_events())
        self.assertEqual(len([e for e in events if e["type"] == "final"]), 1)
        self.assertTrue(any(not final for _, final in engine.calls))
        self.assertTrue(engine.calls[-1][1])
        self.assertEqual(events[-1]["text"], "FINAL")
        expected = preprocess_predictive(raw)
        np.testing.assert_array_equal(engine.calls[-1][0][:len(expected)], expected)
        self.assertLess(len(engine.calls[-1][0]) - len(expected), 8)
        self.assertTrue(all(e["frontend_maximum_delay_seconds"] == .251 for e in events))

    def test_short_candidate_is_not_live_authorization(self) -> None:
        with self.assertRaises(ValueError):
            StreamSession(PolicyEngine(), InputContract(preprocessing="buffered-extrapolated-v1",
                          mode="live", device_qualified=True, units="microvolts"))

    def test_paced_harness_covers_every_packet_and_one_endpoint(self) -> None:
        from scripts.replay_latency_candidate import paced
        raw = np.random.default_rng(15).normal(0, 20, (1107, 8))
        result = paced(PolicyEngine(), dict(id="synthetic", split="calibration", text="final"), raw)
        self.assertEqual(len(result["packet_responses"]), 23)
        self.assertEqual((result["drops"], result["duplicate_finals"], result["word_edits"]), (0, 0, 0))
        self.assertLessEqual(result["max_queue"], 8)
        self.assertTrue(result["partial_response_seconds"])
        self.assertTrue(all(r["latency_seconds"] >= 0 for r in result["packet_responses"]))
        self.assertEqual(result["packet_responses"][-1]["type"], "final")
        self.assertEqual(result["final_text"], "FINAL")

    def fixture(self, root: Path) -> tuple[dict, dict, dict, Path, Path]:
        artifact = root / "frozen.txt"
        artifact.write_text("frozen", encoding="ascii")
        selected = dict(frontend=dict(core_samples=50, left_samples=2000, right_samples=200,
                                      initial_crop=8), frontend_kind="buffered-extrapolated-v1", beam=150)
        selection = dict(complete=True, passed=True, gates=dict(per=True, wer=True), selected=selected,
                         protected_artifacts={str(artifact): sha256(artifact)},
                         checkpoint_sha256="checkpoint", protocol_sha256="protocol")
        confirmation = deepcopy(selection)
        a, b = root / "selection.json", root / "confirmation.json"
        bundle = dict(inference_policy=POLICY.copy(), live_qualified=False, latency_source_sha256={},
                      beam_size=150, frontend=PredictiveConfig().to_dict(),
                      assets=dict(checkpoint=dict(sha256="checkpoint")))
        self.save(bundle, selection, confirmation, a, b)
        return bundle, selection, confirmation, a, b

    def save(self, bundle: dict, selection: dict, confirmation: dict, a: Path, b: Path) -> None:
        a.write_text(json.dumps(selection), encoding="ascii")
        confirmation["selection_sha256"] = sha256(a)
        b.write_text(json.dumps(confirmation), encoding="ascii")
        bundle["latency_evidence"] = {key: dict(path=str(path), sha256=sha256(path))
                                      for key, path in (("selection", a), ("confirmation", b))}

    def test_evidence_requires_both_complete_gates_and_unchanged_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            bundle, selection, confirmation, a, b = self.fixture(root)
            verify_policy(bundle)
            for key in ("complete", "passed"):
                changed = deepcopy(selection)
                changed[key] = False
                self.save(bundle, changed, confirmation, a, b)
                with self.assertRaises(ValueError):
                    verify_policy(bundle)
            changed = deepcopy(selection)
            changed["gates"]["wer"] = False
            self.save(bundle, changed, confirmation, a, b)
            with self.assertRaises(ValueError):
                verify_policy(bundle)
            self.save(bundle, selection, confirmation, a, b)
            (root / "frozen.txt").write_text("changed", encoding="ascii")
            with self.assertRaises(ValueError):
                verify_policy(bundle)

    def test_evidence_rejects_runtime_or_confirmation_drift(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            bundle, selection, confirmation, a, b = self.fixture(Path(folder))
            bundle["beam_size"] = 10
            with self.assertRaises(ValueError):
                verify_policy(bundle)
            bundle["beam_size"] = 150
            confirmation["protocol_sha256"] = "different"
            self.save(bundle, selection, confirmation, a, b)
            with self.assertRaises(ValueError):
                verify_policy(bundle)


if __name__ == "__main__":
    unittest.main()
