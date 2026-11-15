"""Replay timing and abstention regressions without a browser or speech device."""

import asyncio
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

from mona_runtime.replay import run


class ReplaySocket:
    def __init__(self, speak: bool) -> None:
        self.speak = speak
        self.events: list[dict] = []
        self.audio_acks: list[int] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None

    async def recv(self) -> str:
        if not self.events:
            raise AssertionError("Replay waited for nonexistent speech")
        return json.dumps(self.events.pop(0))

    def phrase(self, number: int, reason: str) -> list[dict]:
        return [
            {"type": "final", "session": "test", "phrase_id": number,
             "reason": reason, "speakable": True, "text": "TEST", "processing_seconds": .01},
            {"type": "audio", "session": "test", "phrase_id": number,
             "synthesis_seconds": .02, "url": f"/audio/{number}"},
        ]

    async def send(self, payload: str) -> None:
        message = json.loads(payload)
        kind = message["type"]
        if kind == "start":
            self.events.append({"type": "started", "next_seq": 0, "next_sample": 0})
        elif kind == "samples":
            if self.speak:
                self.events.extend(self.phrase(0, "window_limit"))
            self.events.append({"type": "ack", "next_seq": 1, "next_sample": 8})
        elif kind == "finalize":
            if self.speak:
                self.events.extend(self.phrase(1, "manual"))
            else:
                self.events.append({"type": "final", "session": "test", "phrase_id": 0,
                                    "reason": "manual", "speakable": False, "text": "",
                                    "processing_seconds": .01})
            self.events.append({"type": "ack"})
        elif kind == "audio_ack":
            self.audio_acks.append(message["phrase_id"])


class ReplayTests(unittest.TestCase):
    fixture = {"samples": [[1.] * 8] * 8, "contract": {"mode": "replay", "sample_rate": 1000}}

    def test_empty_final_never_waits_for_audio(self):
        socket = ReplaySocket(False)
        with patch("mona_runtime.replay.connect", return_value=socket):
            report = asyncio.run(run("ws://127.0.0.1/ws", self.fixture, 128, False, 1, 0))
        result = report["results"][0]
        self.assertEqual(result["audio_count"], 0)
        self.assertIsNone(result["endpoint_to_audio_delivery_seconds"])
        self.assertEqual(result["phrase_timings"], [])

    def test_multiple_finals_ack_all_audio_and_keep_phrase_timings(self):
        socket = ReplaySocket(True)
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\x01\x00" * 160)
        response = SimpleNamespace(read=lambda: buffer.getvalue())
        with patch("mona_runtime.replay.connect", return_value=socket), patch(
            "mona_runtime.replay.urllib.request.urlopen", return_value=response
        ):
            report = asyncio.run(run("ws://127.0.0.1/ws", self.fixture, 128, False, 1, 0))
        result = report["results"][0]
        self.assertEqual(socket.audio_acks, [0, 1])
        self.assertEqual(result["audio_count"], 2)
        self.assertEqual(report["duplicate_final_events"], 0)
        first, second = result["phrase_timings"]
        self.assertIsNone(first["manual_endpoint_to_audio_delivery_seconds"])
        self.assertEqual(result["endpoint_to_audio_delivery_seconds"],
                         second["manual_endpoint_to_audio_delivery_seconds"])
        self.assertGreaterEqual(first["final_to_audio_delivery_seconds"], 0)
        self.assertGreaterEqual(second["final_to_audio_delivery_seconds"], 0)

    def test_invalid_replay_rejected_before_connection(self):
        for samples in ([], [[1.] * 7], [[float("nan")] * 8]):
            with self.subTest(samples=samples), patch("mona_runtime.replay.connect") as connect:
                with self.assertRaises(ValueError):
                    asyncio.run(run("ws://127.0.0.1/ws", {**self.fixture, "samples": samples},
                                    128, False, 1, 0))
                connect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
