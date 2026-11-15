"""Offline WAV synthesis and bounded, deduplicated phrase queues."""

import asyncio
import base64
from collections import deque
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import time
import uuid
import wave


class LocalTTS:
    def __init__(self, directory: Path) -> None:
        self.directory = directory.resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.engine = "windows-sapi" if os.name == "nt" else "espeak-ng"
        if os.name != "nt" and shutil.which("espeak-ng") is None:
            raise RuntimeError("Install espeak-ng for local Linux speech synthesis")

    def synthesize(self, text: str) -> dict:
        text = text.strip()
        if not text or len(text) > 2000 or any(ord(x) < 32 and x not in "\n\t" for x in text):
            raise ValueError("Speech text must contain 1..2000 printable characters")
        ident = uuid.uuid4().hex
        path = self.directory / f"{ident}.wav"
        started = time.perf_counter()
        if os.name == "nt":
            payload = base64.b64encode(json.dumps({"text": text, "path": str(path)}).encode()).decode()
            script = "$p=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('" + payload + "'))|ConvertFrom-Json; "
            script += "$v=New-Object -ComObject SAPI.SpVoice; $s=New-Object -ComObject SAPI.SpFileStream; "
            script += "$s.Format.Type=22; try {$s.Open($p.path,3,$false); $v.AudioOutputStream=$s; [void]$v.Speak($p.text); [Console]::WriteLine($v.Voice.GetDescription())} finally {$s.Close()}"
            encoded = base64.b64encode(script.encode("utf-16le")).decode()
            completed = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                           check=True, capture_output=True, timeout=30,
                           creationflags=subprocess.CREATE_NO_WINDOW)
            voice = completed.stdout.decode(errors="replace").strip()
            version = "Installed Windows SAPI; OS " + platform.version()
        else:
            subprocess.run(["espeak-ng", "-v", "en-us", "-w", str(path), "--stdin"],
                           input=text.encode(), check=True, capture_output=True, timeout=30)
            voice = "en-us"
            version = subprocess.check_output(["espeak-ng", "--version"], timeout=5).decode().strip()
        with wave.open(str(path), "rb") as audio:
            rate, channels, frames, width = (audio.getframerate(), audio.getnchannels(),
                                             audio.getnframes(), audio.getsampwidth())
            if channels != 1 or width != 2 or frames == 0:
                raise RuntimeError("TTS did not produce nonempty mono PCM16 audio")
        # Audio is an ephemeral local cache, not an unbounded recording store.
        files = sorted(self.directory.glob("*.wav"), key=lambda p: p.stat().st_mtime_ns)
        for expired in files[:-64]:
            expired.unlink(missing_ok=True)
        return {"audio_id": ident, "path": str(path), "engine": self.engine, "voice": voice,
                "engine_version": version, "sample_rate": rate,
                "channels": channels, "sample_width": width, "duration_seconds": frames / rate,
                "synthesis_seconds": time.perf_counter() - started}


class SpeechQueue:
    """One worker per session; deduplication is bounded and explicit, not durable exactly-once audio."""

    def __init__(self, backend: LocalTTS, maximum: int = 8) -> None:
        self.backend = backend
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=maximum)
        self.seen: set[tuple] = set()
        self.order: deque[tuple] = deque()
        self.generation = 0
        self.muted = False

    def submit(self, event: dict) -> bool:
        if not event.get("speakable") or event.get("type") != "final" or self.muted:
            return False
        key = (event["session"], event["phrase_id"])
        if key in self.seen:
            return False
        self.queue.put_nowait((self.generation, dict(event)))
        self.seen.add(key)
        self.order.append(key)
        if len(self.order) > 4096:
            self.seen.remove(self.order.popleft())
        return True

    def cancel(self) -> None:
        self.generation += 1
        while not self.queue.empty():
            self.queue.get_nowait()
            self.queue.task_done()

    async def next_audio(self) -> dict | None:
        generation, event = await self.queue.get()
        try:
            result = await asyncio.to_thread(self.backend.synthesize, event["text"])
            if generation != self.generation or self.muted:
                Path(result["path"]).unlink(missing_ok=True)
                return None
            return {"schema": 1, "type": "audio", "session": event["session"],
                    "phrase_id": event["phrase_id"], "revision": event["revision"],
                    **{k: v for k, v in result.items() if k != "path"}}
        finally:
            self.queue.task_done()
