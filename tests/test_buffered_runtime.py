"""Delayed frontend integration, endpoint drain and honest model metadata."""

import unittest
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import wave

import numpy as np
import torch
from fastapi.testclient import TestClient

from mona_runtime.engine import StreamSession, frontend_config, read_bundle
from mona_runtime.frontend import BufferedFrontendConfig, BufferedOfflinePreprocessor
from mona_runtime.input_contract import InputContract
from mona_runtime.stream import InputContract as LegacyInputContract
from mona_runtime.release import create_bundle
from mona_runtime.service import create_app


class RecordingEngine:
    identity = "offline-diagnostic"

    def __init__(self, window: int = 16384) -> None:
        self.bundle = dict(preprocessing="prepared-v1", input_preprocessing="buffered-offline-v1",
                           frontend=BufferedFrontendConfig().to_dict(), live_qualified=False)
        self.window = window
        self.finals = []

    def decode(self, x: np.ndarray) -> dict:
        self.finals.append(x.copy())
        return dict(text="REPLAY ONLY", confidence=.9, processing_seconds=0)

    def health(self) -> dict:
        return dict(software_ready=True, live_ready=False, model_identity=self.identity,
                    preprocessing="prepared-v1", input_preprocessing="buffered-offline-v1",
                    frontend=self.bundle["frontend"])


class FakeSpeech:
    engine = "mock-not-physical-audio"

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def synthesize(self, text: str) -> dict:
        ident = "00000000000000000000000000000001"
        path = self.directory / (ident + ".wav")
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\x01\x00" * 160)
        return dict(path=str(path), audio_id=ident)


class BufferedRuntimeTests(unittest.TestCase):
    def test_legacy_training_contract_is_unchanged(self) -> None:
        self.assertEqual(InputContract().to_dict(), LegacyInputContract().to_dict())
        with self.assertRaises(ValueError):
            LegacyInputContract(preprocessing="buffered-offline-v1")

    def test_contract_requires_raw_1000_hz(self) -> None:
        with self.assertRaises(ValueError):
            InputContract(preprocessing="buffered-offline-v1", sample_rate=800)
        with self.assertRaises(ValueError):
            InputContract(preprocessing="buffered-offline-v1", mode="prepared_replay")

    def test_websocket_finalize_drains_buffer_before_text_and_audio(self) -> None:
        raw = np.random.default_rng(8).normal(size=(5000, 8))
        engine = RecordingEngine()
        with tempfile.TemporaryDirectory() as folder, patch("mona_runtime.service.LocalTTS", FakeSpeech):
            with TestClient(create_app(audio_dir=Path(folder), engine_override=engine)) as client:
                with client.websocket_connect("/ws") as ws:
                    ws.send_json(dict(type="start", contract=InputContract(preprocessing="buffered-offline-v1").to_dict()))
                    self.assertEqual(ws.receive_json()["type"], "started")
                    for start in range(0, len(raw), 500):
                        ws.send_json(dict(type="samples", schema=1, seq=start // 500, start=start,
                                          timestamp=start / 1000, samples=raw[start:start + 500].tolist()))
                        while ws.receive_json()["type"] != "ack":
                            pass
                    ws.send_json(dict(type="finalize"))
                    events = []
                    while not any(e["type"] == "ack" for e in events) or not any(e["type"] == "audio" for e in events):
                        events.append(ws.receive_json())
                    final = [e for e in events if e["type"] == "final"]
                    self.assertEqual(len(final), 1)
                    self.assertGreater(next(e for e in events if e["type"] == "ack")["preprocessing_seconds"], 0)
                    direct = BufferedOfflinePreprocessor()
                    expected = np.concatenate([direct.process(raw), direct.flush()])
                    self.assertEqual(final[0]["buffered_samples"], len(expected))
                    np.testing.assert_array_equal(engine.finals[-1], expected)
                    self.assertEqual(final[0]["text"], "REPLAY ONLY")

    def test_packaged_adapter_is_explicit_hash_bound_and_never_live(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint = root / "input.pt"
            torch.save(dict(state_dict={}, config={}, tokens=["a", "_"], preprocessing="prepared-v1"), checkpoint)
            lexicon, lm = root / "lexicon.txt", root / "lm.binary"
            lexicon.write_text("a a\n")
            lm.write_bytes(b"test-only")
            with self.assertRaises(ValueError):
                create_bundle(checkpoint, root / "wrong", lexicon, lm, "causal-v1", 256)
            target = create_bundle(checkpoint, root / "release", lexicon, lm, "prepared-v1", 256,
                                   input_preprocessing="buffered-offline-v1")
            bundle = read_bundle(target)
            self.assertFalse(bundle["live_qualified"])
            self.assertEqual(bundle["preprocessing"], "prepared-v1")
            bundle["frontend_source_sha256"] = "changed"
            target.write_text(json.dumps(bundle))
            with self.assertRaises(ValueError):
                read_bundle(target)

    def test_training_metadata_is_not_relabelled(self) -> None:
        engine = RecordingEngine()
        self.assertIsNotNone(frontend_config(engine.bundle))
        self.assertEqual(engine.bundle["preprocessing"], "prepared-v1")
        engine.bundle["preprocessing"] = "causal-v1"
        with self.assertRaises(ValueError):
            frontend_config(engine.bundle)

    def session(self, window: int = 16384) -> tuple[StreamSession, RecordingEngine]:
        engine = RecordingEngine(window)
        session = StreamSession(engine, InputContract(preprocessing="buffered-offline-v1"), hop_samples=window)
        return session, engine

    def test_flush_retains_all_tail_and_continuous_packet_clock(self) -> None:
        raw = np.random.default_rng(3).normal(0, 20, (5000, 8))
        session, engine = self.session()
        for start in range(0, len(raw), 100):
            session.feed(dict(schema=1, seq=start // 100, start=start,
                              timestamp=start / 1000, samples=raw[start:start + 100]))
        events = session.finalize_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["frontend_maximum_delay_seconds"], 2.251)
        direct = BufferedOfflinePreprocessor()
        expected = np.concatenate([direct.process(raw), direct.flush()])
        np.testing.assert_array_equal(engine.finals[-1], expected)
        self.assertEqual(session.cursor.sample, 5000)
        session.feed(dict(schema=1, seq=50, start=5000, timestamp=5.0, samples=raw[:100]))
        self.assertEqual(session.cursor.sample, 5100)

    def test_flush_may_emit_multiple_window_finals_without_truncation(self) -> None:
        raw = np.random.default_rng(2).normal(size=(4000, 8))
        session, engine = self.session(256)
        feed_events = []
        for start in range(0, len(raw), 100):
            feed_events.extend(session.feed(dict(schema=1, seq=start // 100, start=start,
                                                 timestamp=start / 1000, samples=raw[start:start + 100])))
        tail = session.finalize_events()
        self.assertGreater(len(tail), 1)
        direct = BufferedOfflinePreprocessor()
        expected = np.concatenate([direct.process(raw), direct.flush()])
        np.testing.assert_array_equal(np.concatenate(engine.finals), expected)
        all_events = feed_events + tail
        self.assertEqual(len({e["phrase_id"] for e in all_events}), len(all_events))
        self.assertTrue(all(e["type"] == "final" for e in all_events))

    def test_no_implicit_adapter_or_live_promotion(self) -> None:
        with self.assertRaises(ValueError):
            StreamSession(RecordingEngine(), InputContract())
        with self.assertRaises(ValueError):
            StreamSession(RecordingEngine(), InputContract(preprocessing="buffered-offline-v1", mode="live",
                                                          device_qualified=True, units="microvolts"))


if __name__ == "__main__":
    unittest.main()
