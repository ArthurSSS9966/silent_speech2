"""CPU-only lifecycle and measurement isolation checks for the opt-in service."""

import json
from pathlib import Path
import tempfile
import threading
import unittest
import uuid
import wave
from unittest.mock import patch

from fastapi.testclient import TestClient

from mona_runtime.assets import sha256
from mona_runtime.continuous_service import create_continuous_app
from mona_runtime.service import create_app


class Engine:
    bundle = {"preprocessing": "causal-v1"}
    window = 512
    identity = "test-only"

    def health(self) -> dict:
        return {"software_ready": True, "live_ready": False}

    def decode(self, values) -> dict:
        return {"text": "SAME TEXT", "confidence": 1.0, "phone_ids": [1]}


class Backend:
    engine = "test-persistent"

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.count, self.closed = 0, 0

    def synthesize(self, text: str) -> dict:
        self.count += 1
        ident = uuid.uuid4().hex
        path = self.directory / f"{ident}.wav"
        with wave.open(str(path), "wb") as file:
            file.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            file.writeframes(b"\x01\x00"*160)
        return {"audio_id": ident, "path": str(path)}

    def close(self) -> None:
        self.closed += 1


class ContinuousServiceTests(unittest.TestCase):
    def test_latest_final_discards_inflight_obsolete_synthesis(self) -> None:
        started, release = threading.Event(), threading.Event()
        class SlowBackend(Backend):
            def synthesize(self, text: str) -> dict:
                if self.count == 0:
                    started.set(); release.wait(timeout=5)
                return super().synthesize(text)
        with tempfile.TemporaryDirectory() as directory:
            backend = SlowBackend(Path(directory))
            with TestClient(create_app(audio_dir=Path(directory), engine_override=Engine(),
                    tts_factory=lambda path: backend, latest_speech_only=True)) as client:
                with client.websocket_connect('/ws') as ws:
                    ws.send_json({'type':'start','contract':{}}); ws.receive_json()
                    try:
                        for i in range(2):
                            ws.send_json({'type':'samples','schema':1,'seq':i,'start':i*200,
                                'timestamp':i*.2,'samples':[[.1]*8]*200})
                            while ws.receive_json()['type'] != 'ack': pass
                            ws.send_json({'type':'finalize'})
                            while ws.receive_json()['type'] != 'ack': pass
                            if i==0: self.assertTrue(started.wait(timeout=2))
                    finally:
                        release.set()
                    audio=ws.receive_json()
                    self.assertEqual((audio['type'],audio['phrase_id']),('audio',1))
            self.assertEqual(backend.count,2)
            self.assertEqual(len(list(Path(directory).glob('*.wav'))),1)

    def test_one_backend_two_phrases_and_shutdown(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            backend = Backend(Path(directory))
            with TestClient(create_app(audio_dir=Path(directory), engine_override=Engine(),
                                      tts_factory=lambda path: backend)) as client:
                self.assertEqual(client.get('/health').json()['tts'], backend.engine)
                with client.websocket_connect('/ws') as ws:
                    ws.send_json({'type': 'start', 'contract': {}})
                    session = ws.receive_json()['session']
                    for i in range(2):
                        ws.send_json({'type': 'samples', 'schema': 1, 'seq': i, 'start': i*200,
                                      'timestamp': i*.2, 'samples': [[.1]*8]*200})
                        while ws.receive_json()['type'] != 'ack':
                            pass
                        ws.send_json({'type': 'finalize'})
                        events = []
                        while not (any(e['type']=='audio' for e in events)
                                   and any(e['type']=='ack' for e in events)):
                            events.append(ws.receive_json())
                        final = next(e for e in events if e['type']=='final')
                        audio = next(e for e in events if e['type']=='audio')
                        self.assertEqual((final['session'], final['phrase_id']), (session, i))
                        self.assertEqual(audio['phrase_id'], i)
                        self.assertEqual(client.get(audio['url']).status_code, 200)
            self.assertEqual((backend.count, backend.closed), (2, 1))

    def test_failed_factory_is_not_ready(self) -> None:
        def failed(path: Path):
            raise RuntimeError('worker unavailable')
        with TestClient(create_app(engine_override=Engine(), tts_factory=failed)) as client:
            value = client.get('/health').json()
            self.assertFalse(value['software_ready'])
            self.assertIn('worker unavailable', value['error'])

    def test_default_still_selects_local_tts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            backend = Backend(Path(directory))
            with patch('mona_runtime.service.LocalTTS', return_value=backend) as factory:
                with TestClient(create_app(audio_dir=Path(directory), engine_override=Engine())):
                    factory.assert_called_once_with(Path(directory).resolve())
            self.assertEqual(backend.closed, 1)

    def test_measurements_are_same_origin_and_non_overwriting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'observations').mkdir()
            fixture = root/'fixture.json'
            fixture.write_text('{"samples": []}')
            manifest = {'candidate':'unused', 'protected':{}, 'token':'local-test',
                        'protocol':{'maximum_records':1000},
                        'records':[{'fixture':str(fixture),'fixture_sha256':sha256(fixture)}]}
            (root/'manifest.json').write_text(json.dumps(manifest))
            client = TestClient(create_continuous_app(root, Engine(), Backend))
            try:
                self.assertEqual(client.get('/continuous-fixture/0').status_code, 200)
                headers = {'origin':'http://testserver','x-e2e-token':'local-test'}
                self.assertEqual(client.post('/continuous-summary',json={}).status_code,403)
                self.assertEqual(client.post('/continuous-summary',json={'samples':[]},headers=headers).status_code,400)
                self.assertEqual(client.post('/continuous-summary',json={'complete':False},headers=headers).status_code,200)
                self.assertEqual(client.post('/continuous-summary',json={},headers=headers).status_code,409)
                fixture.write_text('{}')
                self.assertEqual(client.get('/continuous-fixture/0').status_code,409)
                self.assertEqual(client.post('/continuous-observation/1000',json={},headers=headers).status_code,400)
            finally:
                client.close()


if __name__ == '__main__':
    unittest.main()
