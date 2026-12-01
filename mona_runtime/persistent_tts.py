"""Opt-in SAPI experiment; the default LocalTTS and service are unchanged."""

import base64
import json
import os
from pathlib import Path
import platform
import queue
import subprocess
import threading
import time
import uuid
import wave


class JsonLineWorker:
    """Bound one owned subprocess with a single serial request stream."""

    def __init__(self, command: list[str], timeout: float = 30) -> None:
        if not 0 < timeout <= 60:
            raise ValueError("Worker timeout must be in (0, 60]")
        self.timeout = timeout
        self.messages: queue.Queue = queue.Queue(maxsize=4)
        self.closed = False
        self.lock = threading.Lock()
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        try:
            self.ready = self._receive()
            if self.ready.get("ready") is not True:
                raise RuntimeError("Worker did not report readiness")
        except Exception:
            self.close()
            raise

    def _read(self) -> None:
        try:
            while True:
                line = self.process.stdout.readline(16385)
                if not line:
                    self.messages.put_nowait(RuntimeError("Speech worker exited"))
                    return
                if len(line) > 16384 or not line.endswith("\n"):
                    self.messages.put_nowait(RuntimeError("Invalid worker response length"))
                    return
                self.messages.put_nowait(json.loads(line))
        except Exception as error:
            try:
                self.messages.put_nowait(error)
            except queue.Full:
                pass

    def _receive(self) -> dict:
        try:
            result = self.messages.get(timeout=self.timeout)
        except queue.Empty as error:
            raise TimeoutError("Owned speech worker timed out") from error
        if isinstance(result, Exception):
            raise RuntimeError("Speech worker protocol failed") from result
        if not isinstance(result, dict):
            raise RuntimeError("Speech worker response must be an object")
        return result

    def request(self, message: dict) -> dict:
        with self.lock:
            if self.closed:
                raise RuntimeError("Speech worker is closed; no automatic restart")
            try:
                self.process.stdin.write(json.dumps(message, ensure_ascii=True) + "\n")
                self.process.stdin.flush()
                result = self._receive()
                if result.get("id") != message["id"] or result.get("path") != message["path"]:
                    raise RuntimeError("Speech response identity mismatch")
                return result
            except Exception:
                self._close()
                raise

    def _close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.process.poll() is None:
            try:
                self.process.stdin.close()
                self.process.wait(timeout=1)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()  # Original Popen handle, never a PID search.
                self.process.wait(timeout=5)
        self.reader.join(timeout=2)
        for stream in (self.process.stdin, self.process.stdout):
            if stream and not stream.closed:
                stream.close()

    def close(self) -> None:
        with self.lock:
            self._close()


class PersistentSapiTTS:
    """Reuse one SAPI voice; serialize synthesis, not model inference or playback."""

    engine = "windows-sapi-persistent-candidate"

    def __init__(self, directory: Path, timeout: float = 30) -> None:
        if os.name != "nt":
            raise RuntimeError("The SAPI candidate is Windows-only")
        self.directory = directory.resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        script = Path(__file__).with_name("sapi_worker.ps1").read_text(encoding="utf-8")
        encoded = base64.b64encode(script.encode("utf-16le")).decode()
        started = time.perf_counter()
        self.worker = JsonLineWorker(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded], timeout,
        )
        self.startup_seconds = time.perf_counter() - started
        self.voice = self.worker.ready["voice"]
        self.lock = threading.Lock()

    def synthesize(self, text: str) -> dict:
        text = text.strip()
        if not text or len(text) > 2000 or any(ord(c) < 32 and c not in "\n\t" for c in text):
            raise ValueError("Speech text must contain 1..2000 printable characters")
        started = time.perf_counter()
        with self.lock:
            ident = uuid.uuid4().hex
            path = self.directory / f"{ident}.wav"
            try:
                response = self.worker.request({"id": ident, "path": str(path), "text": text})
                if response["voice"] != self.voice:
                    raise RuntimeError("Speech voice changed during the run")
                with wave.open(str(path), "rb") as audio:
                    rate, channels, frames, width = (audio.getframerate(), audio.getnchannels(),
                                                     audio.getnframes(), audio.getsampwidth())
                    pcm = audio.readframes(frames)
                    if channels != 1 or width != 2 or frames == 0 or not any(pcm):
                        raise RuntimeError("Speech worker returned empty or invalid PCM16")
                for expired in sorted(self.directory.glob("*.wav"), key=lambda p: p.stat().st_mtime_ns)[:-64]:
                    expired.unlink(missing_ok=True)
                return {"audio_id": ident, "path": str(path), "engine": self.engine,
                        "voice": self.voice, "engine_version": "Installed Windows SAPI; OS " + platform.version(),
                        "sample_rate": rate, "channels": channels, "sample_width": width,
                        "duration_seconds": frames / rate,
                        "synthesis_seconds": time.perf_counter() - started,
                        "worker_synthesis_seconds": response["synthesis_seconds"]}
            except Exception:
                self.worker.close()
                path.unlink(missing_ok=True)
                raise

    def close(self) -> None:
        with self.lock:
            self.worker.close()
