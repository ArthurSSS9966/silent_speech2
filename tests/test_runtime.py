"""Protocol, streaming, scoring and queue invariants without acquisition hardware."""

import asyncio
import json
from pathlib import Path
import sys
import tempfile
import unittest
import wave
import io
import time
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mona_runtime.stream import InputContract, PacketCursor, CausalPreprocessor, TextCommitter
from mona_runtime.tts import SpeechQueue
from mona_runtime.service import create_app
from mona_runtime.evaluate import aggregate, score, session_bootstrap
from mona_runtime.training import MONATrainingModule, config_contract, source_losses
from mona_cpu import MONACPU
from mona_runtime.engine import StreamSession
from mona_runtime.personal import prepare_personal, PersonalTrainingDataset
from mona_runtime.qualification import verify_live_evidence
from mona_runtime.bridge import bridge


class FakeEngine:
    bundle = {"preprocessing": "causal-v1"}
    window = 256
    identity = "test-model"

    def decode(self, x):
        return {"text": "TEST WORD", "confidence": 0.9, "phone_ids": [1, 2], "processing_seconds": 0.001}

    def health(self):
        return {"software_ready": True, "live_ready": False, "model_identity": self.identity}


class FakeTTS:
    engine = "test-offline"
    def __init__(self, directory):
        self.directory = directory
        self.count = 0

    def synthesize(self, text):
        self.count += 1
        path = self.directory / f"{self.count}.wav"
        with wave.open(str(path), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            f.writeframes(b"\0\0" * 160)
        return {"path": str(path), "audio_id": str(self.count)}


class StreamingTests(unittest.TestCase):
    def test_chunk_boundary_invariance_all_rates(self):
        source = np.random.default_rng(8).normal(size=(2107, 8))
        for rate in (500, 1000, 2048):
            with self.subTest(rate=rate):
                expected = CausalPreprocessor(rate).process(source)
                pre = CausalPreprocessor(rate)
                pieces = [pre.process(source[i:i + 37]) for i in range(0, len(source), 37)]
                np.testing.assert_allclose(np.concatenate(pieces), expected, rtol=0, atol=1e-7)
                self.assertEqual(len(expected), int((len(source) - 1) * 689.06 / rate) + 1)

    def test_reset_and_no_future_dependency(self):
        source = np.random.default_rng(8).normal(size=(300, 8))
        pre = CausalPreprocessor()
        first = pre.process(source[:100])
        pre.process(source[100:])
        pre.reset()
        np.testing.assert_array_equal(first, pre.process(source[:100]))
        expected = CausalPreprocessor().process(source)
        np.testing.assert_allclose(first, expected[:len(first)], atol=1e-7, rtol=0)

    def test_invalid_causal_inputs(self):
        for value in (np.ones((10, 7)), np.full((10, 8), np.nan)):
            with self.assertRaises(ValueError):
                CausalPreprocessor().process(value)

    def test_unqualified_live_and_prepared_contracts_rejected(self):
        with self.assertRaises(ValueError):
            InputContract(mode="live")
        with self.assertRaises(ValueError):
            InputContract(preprocessing="prepared-v1", mode="replay")
        with self.assertRaises(ValueError):
            InputContract(sample_rate=256)
        InputContract(sample_rate=689.06, mode="prepared_replay", preprocessing="prepared-v1", units="prepared_normalized")

    def test_cursor_rejects_duplicates_gaps_clock_and_nan(self):
        cursor = PacketCursor(InputContract())
        packet = {"schema": 1, "seq": 0, "start": 0, "timestamp": 0, "samples": np.zeros((20, 8)).tolist()}
        cursor.accept(packet)
        for update in ({}, {"seq": 2}, {"seq": 1, "start": 20, "timestamp": 5},
                       {"seq": 1, "start": 20, "timestamp": .02, "samples": [[float("nan")] * 8]}):
            with self.assertRaises(ValueError):
                cursor.accept({**packet, **update})
        self.assertEqual((cursor.sequence, cursor.sample), (1, 20))

    def test_partial_final_revision_and_phrase_identity(self):
        state = TextCommitter("session")
        for _ in range(3):
            partial = state.update("hello world")
        self.assertEqual(partial["stable_words"], 2)
        self.assertFalse(partial["speakable"])
        self.assertEqual(state.update("hello world", True)["phrase_id"], 0)
        abstention = state.update("", True)
        self.assertEqual(abstention["phrase_id"], 1)
        self.assertTrue(abstention["abstained"])
        self.assertFalse(abstention["speakable"])

    def test_model_hop_and_window_events_are_packet_invariant(self):
        def collect(size):
            session = StreamSession(FakeEngine(), InputContract(), session_id="fixed", hop_samples=64)
            source = np.ones((1800, 8))
            events = []
            for i in range(0, len(source), size):
                events.extend(session.feed({"schema": 1, "seq": session.cursor.sequence,
                    "start": i, "timestamp": i / 1000, "samples": source[i:i+size].tolist()}))
            events.append(session.finalize())
            return [(e["type"], e["phrase_id"], e["buffered_samples"], e["text"]) for e in events]
        self.assertEqual(collect(17), collect(128))


class QueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_final_only_dedup_mute_cancel_and_overflow(self):
        with tempfile.TemporaryDirectory() as temp:
            backend = FakeTTS(Path(temp))
            queue = SpeechQueue(backend, maximum=1)
            event = TextCommitter("s").update("hello", True)
            self.assertFalse(queue.submit({**event, "type": "partial"}))
            self.assertTrue(queue.submit(event))
            self.assertFalse(queue.submit(event))
            with self.assertRaises(asyncio.QueueFull):
                queue.submit({**event, "phrase_id": 1})
            result = await queue.next_audio()
            self.assertEqual(result["phrase_id"], 0)
            self.assertEqual(backend.count, 1)
            queue.submit({**event, "phrase_id": 1})
            queue.cancel()
            self.assertTrue(queue.queue.empty())
            queue.muted = True
            self.assertFalse(queue.submit({**event, "phrase_id": 2}))


class ServiceTests(unittest.TestCase):
    def test_monitor_cannot_steal_writer_or_inject_samples(self):
        with tempfile.TemporaryDirectory() as temp:
            with TestClient(create_app(audio_dir=Path(temp), engine_override=FakeEngine())) as client:
                with client.websocket_connect('/ws') as writer:
                    writer.send_json({'type': 'start', 'contract': {}})
                    ident = writer.receive_json()['session']
                    with client.websocket_connect('/ws') as intruder:
                        intruder.send_json({'type': 'start', 'resume_session': ident})
                        self.assertEqual(intruder.receive_json()['type'], 'error')
                    with client.websocket_connect('/ws') as watcher:
                        watcher.send_json({'type': 'watch', 'session': ident})
                        self.assertTrue(watcher.receive_json()['watch_only'])
                        writer.send_json({'type': 'samples', 'schema': 1, 'seq': 0, 'start': 0,
                                          'timestamp': 0, 'samples': np.zeros((10, 8)).tolist()})
                        self.assertEqual(watcher.receive_json()['type'], 'signal')
                        self.assertEqual(writer.receive_json()['type'], 'ack')
                        watcher.send_json({'type': 'samples'})
                        self.assertEqual(watcher.receive_json()['type'], 'error')
                    self.assertTrue(client.get('/sessions').json()['sessions'][0]['connected'])
    def test_unacknowledged_audio_survives_disconnect(self):
        with tempfile.TemporaryDirectory() as temp, patch("mona_runtime.service.LocalTTS", FakeTTS):
            with TestClient(create_app(audio_dir=Path(temp), engine_override=FakeEngine())) as client:
                with client.websocket_connect("/ws") as ws:
                    ws.send_json({"type": "start", "contract": {}})
                    ident = ws.receive_json()["session"]
                    ws.send_json({"type": "samples", "schema": 1, "seq": 0, "start": 0,
                                  "timestamp": 0, "samples": np.zeros((100, 8)).tolist()})
                    self.assertEqual(ws.receive_json()["type"], "ack")
                    ws.send_json({"type": "finalize"})
                    self.assertEqual(ws.receive_json()["type"], "final")
                time.sleep(.1)
                with client.websocket_connect("/ws") as ws:
                    ws.send_json({"type": "start", "resume_session": ident})
                    self.assertEqual(ws.receive_json()["type"], "started")
                    event = ws.receive_json()
                    self.assertEqual(event["type"], "audio")
                    ws.send_json({"type": "audio_ack", "session": ident, "phrase_id": event["phrase_id"]})
                    self.assertEqual(ws.receive_json()["type"], "audio_acked")
    def test_unready_assets_never_report_ready(self):
        with tempfile.TemporaryDirectory() as temp:
            with TestClient(create_app(Path(temp) / "missing.json", Path(temp) / "audio")) as client:
                health = client.get("/health").json()
                self.assertFalse(health["software_ready"])
                self.assertFalse(health["live_ready"])

    def test_schema_ack_error_reset_and_reconnect(self):
        with tempfile.TemporaryDirectory() as temp:
            with TestClient(create_app(audio_dir=Path(temp), engine_override=FakeEngine())) as client:
                self.assertTrue(client.get("/health").json()["software_ready"])
                self.assertFalse(client.get("/health").json()["live_ready"])
                self.assertEqual(client.get("/audio/not-a-uuid").status_code, 400)
                with client.websocket_connect("/ws") as ws:
                    ws.send_json({"type": "start", "contract": {}})
                    started = ws.receive_json()
                    ident = started["session"]
                    ws.send_json({"type": "samples", "schema": 1, "seq": 0, "start": 0,
                                  "timestamp": 0, "samples": np.zeros((10, 8)).tolist()})
                    self.assertEqual(ws.receive_json()["next_seq"], 1)
                    ws.send_json({"type": "samples", "schema": 1, "seq": 0, "start": 0,
                                  "timestamp": 0, "samples": np.zeros((10, 8)).tolist()})
                    self.assertEqual(ws.receive_json()["type"], "error")
                with client.websocket_connect("/ws") as ws:
                    ws.send_json({"type": "start", "resume_session": ident})
                    self.assertEqual(ws.receive_json()["next_sample"], 10)
                    ws.send_json({"type": "reset"})
                    self.assertEqual(ws.receive_json()["next_seq"], 0)

    def test_foreign_browser_origin_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with TestClient(create_app(audio_dir=Path(temp), engine_override=FakeEngine())) as client:
                with self.assertRaises(Exception):
                    with client.websocket_connect("/ws", headers={"origin": "https://example.com"}):
                        pass


class ResearchTests(unittest.TestCase):
    def test_live_activation_fails_without_real_evidence(self):
        with self.assertRaises(ValueError):
            verify_live_evidence({"preprocessing": "causal-v1", "assets": {"checkpoint": {"sha256": "x"}}}, Path('.'))

    def test_personal_data_and_capture_boundary_without_audio(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = np.random.default_rng(2).normal(size=(1200, 8)).astype(np.float32)
            for index in range(3):
                np.save(root / f"raw-{index}.npy", source + index)
            contract = InputContract(units="microvolts", scale_to_training=2).to_dict()
            records = [{"id": str(i), "session": session, "emg_file": f"raw-{i}.npy", "text": text,
                        "articulation": "silent", "label_source": "scripted_prompt"}
                       for i, (session, text) in enumerate([("a", "hello"), ("b", "world"), ("c", "test")])]
            metadata = root / "input.json"
            metadata.write_text(json.dumps({"input_contract": contract, "recordings": records}))
            prepared = root / "cohort"
            manifest = prepare_personal(metadata, prepared, {"a"}, {"b"}, {"c"})
            dataset = PersonalTrainingDataset(prepared, "train", {"preprocessing": "causal-v1", "window_samples": 4096})
            self.assertEqual(manifest["counts"], {"train": 1, "dev": 1, "test": 1})
            item = dataset[0]
            self.assertNotIn("audio_features", item)
            expected = CausalPreprocessor().process(source * 2)
            np.testing.assert_allclose(item["raw_emg"].numpy(), expected[:len(expected)//8*8], rtol=0, atol=1e-7)
            packet = {"schema": 1, "seq": 0, "start": 0, "timestamp": 0, "samples": source[:20].tolist()}
            asyncio.run(bridge(InputContract(**contract), io.StringIO(json.dumps(packet)+'\n'),
                               'ws://127.0.0.1:8765/ws', root / 'capture-log.jsonl', root / 'capture.npy'))
            np.testing.assert_array_equal(np.load(root / 'capture.npy'), source[:20])
            records[1]["emg_file"] = "raw-0.npy"
            metadata.write_text(json.dumps({"input_contract": contract, "recordings": records}))
            with self.assertRaises(ValueError):
                prepare_personal(metadata, root / 'duplicate-cohort', {'a'}, {'b'}, {'c'})
    def test_scoring_explicit_denominators_and_empty_control(self):
        counts = score("a b", "a c d", [1, 2, 3], [1, 3])
        self.assertEqual(counts["word_edits"], 2)
        report = aggregate([{**counts, "hypothesis": "a c d"}])
        self.assertEqual(report["wer"], 1.0)
        self.assertAlmostEqual(report["per"], 1 / 3)
        self.assertIsNone(session_bootstrap([{**counts, "hypothesis": "a c d", "session": "one"}]))

    def test_resume_config_contract_allows_only_runtime_and_epoch_changes(self):
        config = {"epochs": 2, "accelerator": "cpu", "learning_rate": .001}
        self.assertEqual(config_contract(config), config_contract({**config, "epochs": 3}))
        self.assertNotEqual(config_contract(config), config_contract({**config, "learning_rate": .01}))

    def test_original_loss_formulas_execute_and_differentiate(self):
        functions = source_losses()
        x = torch.randn(8, 16, requires_grad=True)
        y = torch.randn(8, 16, requires_grad=True)
        loss = functions["nobatch_cross_contrastive_loss"](x, y)
        loss += functions["supervised_contrastive_loss"](torch.cat([x, y]), torch.arange(8).repeat(2))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_audio_emg_joint_objective_masks_missing_phones(self):
        repo = Path(__file__).resolve().parents[1]
        config = json.loads((repo / "configs/software-smoke.json").read_text())
        config["window_samples"] = 256
        config["loss_weights"] = {"emg_ctc": 1., "audio_ctc": 1., "crossCon": 1., "supTcon": .1}
        model = MONATrainingModule(config, [str(i) for i in range(40)] + ["_"], "data")
        rows = [{"raw_emg": torch.randn(160, 8), "audio_features": torch.randn(20, 80),
                 "text_int": torch.tensor([1, 2, 3]), "phonemes": torch.full((20,), -1), "silent": False} for _ in range(2)]
        terms, _, _ = model.objective(rows)
        self.assertEqual(float(terms["supTcon"]), 0)
        terms["loss"].backward()
        self.assertTrue(torch.isfinite(model.network.w_out.weight.grad).all())


if __name__ == "__main__":
    unittest.main()
