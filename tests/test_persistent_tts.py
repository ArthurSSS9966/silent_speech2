"""No GPU, SAPI or audio hardware is needed for lifecycle/queue invariants."""

import asyncio
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mona_runtime.persistent_tts import JsonLineWorker, PersistentSapiTTS
from mona_runtime.tts import SpeechQueue


def fake_worker(body: str) -> JsonLineWorker:
    source = "import sys,json,time\nprint(json.dumps({'ready': True}),flush=True)\n" + body
    return JsonLineWorker([sys.executable, "-u", "-c", source], timeout=2)


class WorkerTests(unittest.TestCase):
    def test_roundtrip_and_clean_close(self) -> None:
        worker = fake_worker("for line in sys.stdin:\n print(line.strip(),flush=True)")
        try:
            for i in range(3):
                message = {"id": str(i), "path": str(i), "text": "quotes ' $ ` \n Unicode \u6d4b\u8bd5"}
                self.assertEqual(worker.request(message), message)
        finally:
            worker.close()
        self.assertIsNotNone(worker.process.poll())
        self.assertFalse(worker.reader.is_alive())
        worker.close()
        with self.assertRaises(RuntimeError):
            worker.request({"id": "late", "path": "late"})

    def test_timeout_reaps_only_owned_child(self) -> None:
        worker = fake_worker("sys.stdin.readline()\ntime.sleep(60)")
        worker.timeout = .1
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            worker.request({"id": "x", "path": "x"})
        self.assertLess(time.monotonic() - started, 5)
        self.assertIsNotNone(worker.process.poll())

    def test_wrong_identity_fails_closed(self) -> None:
        worker = fake_worker("sys.stdin.readline()\nprint(json.dumps({'id':'wrong','path':'x'}),flush=True)")
        with self.assertRaisesRegex(RuntimeError, "identity"):
            worker.request({"id": "x", "path": "x"})
        self.assertIsNotNone(worker.process.poll())

    def test_malformed_and_eof_fail_closed(self) -> None:
        for statement in ["print('garbage',flush=True)", "pass", "print('x'*17000,flush=True)"]:
            worker = fake_worker("sys.stdin.readline()\n" + statement)
            with self.assertRaises(RuntimeError):
                worker.request({"id": "x", "path": "x"})
            self.assertIsNotNone(worker.process.poll())

    def test_concurrent_requests_remain_serial(self) -> None:
        worker = fake_worker("for line in sys.stdin:\n time.sleep(.01)\n print(line.strip(),flush=True)")
        results = []
        def request(i: int) -> None:
            results.append(worker.request({"id": str(i), "path": str(i)}))
        threads = [threading.Thread(target=request, args=(i,)) for i in range(8)]
        try:
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=5)
            self.assertEqual({r["id"] for r in results}, {str(i) for i in range(8)})
        finally:
            worker.close()

    def test_invalid_text_does_not_touch_worker(self) -> None:
        backend = PersistentSapiTTS.__new__(PersistentSapiTTS)
        for text in ["", " ", "x" * 2001, "bad\x00text"]:
            with self.assertRaises(ValueError):
                backend.synthesize(text)


class QueueCompatibilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_during_synthesis_discards_only_stale_audio(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "audio.wav"
            started, release = threading.Event(), threading.Event()
            class Backend:
                def synthesize(self, text: str) -> dict:
                    started.set()
                    release.wait(timeout=3)
                    path.write_bytes(b"test")
                    return {"path": str(path), "audio_id": "test"}
            queue = SpeechQueue(Backend())
            event = {"type": "final", "speakable": True, "session": "s", "phrase_id": 1,
                     "revision": 1, "text": "test"}
            self.assertTrue(queue.submit(event))
            self.assertFalse(queue.submit(event))
            task = asyncio.create_task(queue.next_audio())
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 2))
                queue.cancel()
            finally:
                release.set()
            self.assertIsNone(await asyncio.wait_for(task, 3))
            self.assertFalse(path.exists())
            await asyncio.wait_for(queue.queue.join(), 1)


if __name__ == "__main__":
    unittest.main()
