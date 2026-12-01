"""Loopback-first text/audio service; no microphone or reference-text inference."""

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import re
import time
from typing import Callable

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
import torch
import numpy as np

from mona_runtime.engine import InferenceEngine, StreamSession
from mona_runtime.input_contract import InputContract
from mona_runtime.tts import LocalTTS, SpeechQueue


def create_app(bundle_path: Path | None = None, audio_dir: Path | None = None,
               engine_override: object | None = None,
               tts_factory: Callable[[Path], object] | None = None,
               latest_speech_only: bool = False) -> FastAPI:
    audio_dir = (audio_dir or Path(os.environ.get("MONA_AUDIO_DIR", "prepared/audio"))).resolve()
    sessions: dict[str, dict] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        torch.set_num_threads(int(os.environ.get("MONA_THREADS", "4")))
        app.state.engine = engine_override
        app.state.tts = None
        app.state.failure = None
        try:
            if app.state.engine is None:
                path = bundle_path or Path(os.environ.get("MONA_BUNDLE", "prepared/release-raw-diagnostic-v2/bundle.json"))
                app.state.engine = await asyncio.to_thread(InferenceEngine, path, os.environ.get("MONA_DEVICE", "cpu"))
            app.state.tts = await asyncio.to_thread(tts_factory or LocalTTS, audio_dir)
        except Exception as error:
            app.state.failure = f"{type(error).__name__}: {error}"
        yield
        for record in sessions.values():
            record["speech"].cancel()
            record["worker"].cancel()
        for record in sessions.values():
            try:
                await record["worker"]
            except asyncio.CancelledError:
                pass
        sessions.clear()
        close = getattr(app.state.tts, "close", None)
        if close is not None:
            await asyncio.to_thread(close)

    app = FastAPI(title="MONA Local Research Console", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    async def broadcast(record: dict, event: dict, watchers_only: bool = False) -> None:
        for sender in ([record["sender"]] if record["sender"] and not watchers_only else []) + list(record["watchers"]):
            try:
                await asyncio.wait_for(sender(event), timeout=2)
            except (WebSocketDisconnect, RuntimeError, asyncio.TimeoutError):
                if sender in record["watchers"]:
                    record["watchers"].remove(sender)
                elif record["sender"] is sender:
                    record["sender"] = None

    async def produce_audio(record: dict) -> None:
        while True:
            try:
                event = await record["speech"].next_audio()
                if event:
                    event["url"] = f"/audio/{event['audio_id']}"
                    key = (event["session"], event["phrase_id"])
                    record["outbox"][key] = event
                    if len(record["outbox"]) > 8:
                        record["outbox"].pop(next(iter(record["outbox"])))
                    await broadcast(record, event)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                if record["sender"]:
                    await record["sender"]({"type": "error", "stage": "tts", "message": str(error)})

    @app.get("/health")
    async def health() -> dict:
        if app.state.failure or app.state.engine is None:
            return {"software_ready": False, "live_ready": False, "error": app.state.failure}
        return {**app.state.engine.health(), "tts": app.state.tts.engine, "active_sessions": len(sessions)}

    @app.get("/sessions")
    async def session_list() -> dict:
        return {"sessions": [{"id": key, "contract": value["session"].contract.to_dict(),
                               "connected": value["connected"]} for key, value in sessions.items()]}

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(Path(__file__).parent / "web/index.html")

    @app.get("/fixture")
    async def fixture() -> dict:
        path = Path(os.environ.get("MONA_FIXTURE", "prepared/release-raw-diagnostic-v2/fixture.json"))
        if not path.is_file():
            raise HTTPException(404, "No explicitly installed replay fixture")
        if path.stat().st_size > 2000000:
            raise HTTPException(413, "Replay fixture too large")
        value = json.loads(path.read_text())
        if "text" in value or "reference" in value:
            raise HTTPException(500, "Replay fixture must not contain reference text")
        return value

    @app.get("/audio/{ident}")
    async def audio(ident: str) -> FileResponse:
        if not re.fullmatch(r"[0-9a-f]{32}", ident):
            raise HTTPException(400, "Invalid audio ID")
        path = audio_dir / f"{ident}.wav"
        if not path.is_file():
            raise HTTPException(404, "Audio expired or unavailable")
        return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    @app.websocket("/ws")
    async def stream(ws: WebSocket) -> None:
        origin = ws.headers.get("origin")
        allowed = {f"http://{ws.headers.get('host')}", f"https://{ws.headers.get('host')}"}
        if origin and origin not in allowed:
            await ws.close(code=1008)
            return
        await ws.accept()
        record = None
        watch_only = False
        lock = asyncio.Lock()

        async def send(event: dict) -> None:
            async with lock:
                await ws.send_json(event)

        try:
            if app.state.failure:
                await send({"type": "error", "stage": "startup", "message": app.state.failure})
                return
            while True:
                raw = await ws.receive_text()
                if len(raw) > 256000:
                    await send({"type": "error", "message": "Packet exceeds limit"})
                    await ws.close(code=1009)
                    return
                try:
                    message = json.loads(raw)
                    kind = message.get("type")
                    if kind == "watch":
                        if record is not None:
                            raise ValueError("Connection already has a session")
                        record = sessions.get(message.get("session"))
                        if record is None or len(record["watchers"]) >= 2:
                            record = None
                            raise ValueError("Adapter session unavailable or watcher capacity reached")
                        watch_only = True
                        record["watchers"].append(send)
                        await send({"type": "started", "session": record["session"].committer.session,
                                    "watch_only": True, "next_seq": record["session"].cursor.sequence,
                                    "next_sample": record["session"].cursor.sample,
                                    "contract": record["session"].contract.to_dict(), **app.state.engine.health()})
                        for event in list(record["outbox"].values()):
                            await send(event)
                    elif kind == "start":
                        if record is not None:
                            raise ValueError("Session already started")
                        for key, value in list(sessions.items()):
                            if not value["connected"] and not value["watchers"] and time.monotonic() - value["session"].last_activity > 600:
                                value["speech"].cancel()
                                value["worker"].cancel()
                                del sessions[key]
                        ident = message.get("resume_session")
                        if ident:
                            candidate = sessions.get(ident)
                            if candidate is None or candidate["connected"]:
                                raise ValueError("Session unavailable or already connected")
                            record = candidate
                        else:
                            if len(sessions) >= 4:
                                raise ValueError("Session capacity reached")
                            contract = InputContract(**message.get("contract", {}))
                            session = StreamSession(app.state.engine, contract)
                            record = {"session": session, "speech": SpeechQueue(app.state.tts), "connected": False,
                                      "sender": None, "outbox": {}, "watchers": []}
                            record["worker"] = asyncio.create_task(produce_audio(record))
                            sessions[session.committer.session] = record
                        record["connected"] = True
                        record["sender"] = send
                        cursor = record["session"].cursor
                        await send({"type": "started", "session": record["session"].committer.session,
                                    "next_seq": cursor.sequence, "next_sample": cursor.sample,
                                    "contract": record["session"].contract.to_dict(), **app.state.engine.health()})
                        for audio_event in list(record["outbox"].values()):
                            await send(audio_event)
                    elif record is None:
                        raise ValueError("Start a session first")
                    elif kind in {"samples", "finalize"}:
                        if watch_only and kind == "samples":
                            raise ValueError("A monitoring client cannot inject acquisition samples")
                        session = record["session"]
                        events = await asyncio.to_thread(session.feed, message) if kind == "samples" else (
                            await asyncio.to_thread(session.finalize_events))
                        for event in events:
                            await broadcast(record, event)
                            try:
                                if latest_speech_only and event.get("speakable"):
                                    record["speech"].cancel()
                                record["speech"].submit(event)
                            except asyncio.QueueFull:
                                await send({"type": "error", "stage": "tts", "message": "Speech queue full; phrase not queued"})
                        if kind == "samples" and record["watchers"]:
                            values = message["samples"]
                            stride = max(1, (len(values) + 31) // 32)
                            await broadcast(record, {"type": "signal", "samples": values[::stride],
                                "signal_quality": session.signal_quality, "input_samples": session.cursor.sample}, watchers_only=True)
                        await send({"type": "ack", "seq": session.cursor.sequence - 1,
                                    "next_seq": session.cursor.sequence, "next_sample": session.cursor.sample,
                                    "preprocessing_seconds": session.last_preprocessing_seconds,
                                    "signal_quality": session.signal_quality})
                    elif kind in {"cancel", "mute"}:
                        record["speech"].cancel()
                        record["outbox"].clear()
                        if kind == "mute":
                            record["speech"].muted = bool(message.get("muted", True))
                        await send({"type": "control", "action": kind, "muted": record["speech"].muted})
                    elif kind == "reset":
                        if watch_only:
                            raise ValueError("Reset acquisition from its owning adapter connection")
                        old_id = record["session"].committer.session
                        record["speech"].cancel()
                        record["outbox"].clear()
                        record["session"].reset()
                        sessions.pop(old_id, None)
                        sessions[record["session"].committer.session] = record
                        await send({"type": "started", "session": record["session"].committer.session,
                                    "next_seq": 0, "next_sample": 0,
                                    "contract": record["session"].contract.to_dict(), **app.state.engine.health()})
                    elif kind == "audio_ack":
                        record["outbox"].pop((message.get("session"), message.get("phrase_id")), None)
                        await send({"type": "audio_acked", "phrase_id": message.get("phrase_id")})
                    else:
                        raise ValueError("Unknown command")
                except (ValueError, TypeError, KeyError, OverflowError, RuntimeError) as error:
                    await send({"type": "error", "stage": "protocol", "message": str(error), "reset_required": True})
        except WebSocketDisconnect:
            pass
        finally:
            if record:
                if watch_only:
                    if send in record["watchers"]:
                        record["watchers"].remove(send)
                else:
                    record["connected"] = False
                    record["sender"] = None

    return app


app = create_app()
