"""Paced, reference-free WebSocket replay and text/audio integration evidence."""

import argparse
import asyncio
import io
import json
from pathlib import Path
import time
from urllib.parse import urlparse
import urllib.request
import wave

import numpy as np
from websockets.asyncio.client import connect


async def run(url: str, fixture: dict, packet_size: int, paced: bool,
              cycles: int, duration: float, play: bool = False) -> dict:
    parsed = urlparse(url)
    if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Replay transports research data to loopback hosts only")
    if not 1 <= packet_size <= 500:
        raise ValueError("Packet size outside protocol bounds")
    samples = np.asarray(fixture["samples"], dtype=np.float32)
    if samples.ndim != 2 or samples.shape[1] != 8 or not len(samples):
        raise ValueError("Replay requires a nonempty samples-by-eight-channel array")
    if not np.isfinite(samples).all():
        raise ValueError("Replay samples must be finite")
    if cycles < 1 or duration < 0:
        raise ValueError("Use positive cycles and nonnegative duration")
    contract = fixture["contract"]
    if contract["mode"] not in {"replay", "prepared_replay"}:
        raise ValueError("Replay never claims live acquisition")
    results = []
    stages = {"preprocessing_seconds": [], "model_seconds": [], "beam_seconds": []}
    startup = time.monotonic()
    partials = duplicates = 0
    processing = []
    cycle_start = startup
    async with connect(url, max_size=2000000, max_queue=4) as ws:
        async def receive() -> dict:
            event = json.loads(await asyncio.wait_for(ws.recv(), timeout=40))
            event["client_received_seconds"] = time.monotonic() - cycle_start
            if event["type"] == "error":
                raise RuntimeError(event.get("message"))
            return event

        async def until(kind: str) -> tuple[dict, list[dict]]:
            received = []
            while True:
                event = await receive()
                received.append(event)
                if event["type"] == kind:
                    return event, received

        for cycle in range(100000):
            if (duration and time.monotonic() - startup >= duration) or (not duration and cycle >= cycles):
                break
            await ws.send(json.dumps({"type": "reset"} if cycle else {"type": "start", "contract": contract}))
            state, _ = await until("started")
            start = time.monotonic()
            cycle_start = start
            event_trace = []
            last_sample_at = start + (len(samples) - 1) / contract["sample_rate"] if paced else start
            for index in range(0, len(samples), packet_size):
                chunk = samples[index:index + packet_size]
                if paced:
                    target = start + (index + len(chunk) - 1) / contract["sample_rate"]
                    await asyncio.sleep(max(0, target - time.monotonic()))
                await ws.send(json.dumps({"type": "samples", "schema": 1, "seq": state["next_seq"],
                    "start": state["next_sample"], "timestamp": index / contract["sample_rate"],
                    "samples": chunk.tolist()}))
                state, received = await until("ack")
                event_trace.extend(received)
            endpoint_at = time.monotonic()
            await ws.send(json.dumps({"type": "finalize"}))
            _, received = await until("ack")
            event_trace.extend(received)
            finals = [e for e in event_trace if e["type"] == "final"]
            wanted = {(e["session"], e["phrase_id"]) for e in finals if e.get("speakable")}
            audio_events = {(e["session"], e["phrase_id"]): e for e in event_trace if e["type"] == "audio"}
            while wanted - audio_events.keys():
                event = await receive()
                event_trace.append(event)
                if event["type"] == "audio":
                    audio_events[(event["session"], event["phrase_id"])] = event
            phrase_timings = []
            for final in finals:
                identity = (final["session"], final["phrase_id"])
                audio = audio_events.get(identity)
                if audio is not None:
                    phrase_timings.append({
                        "phrase_id": final["phrase_id"], "reason": final["reason"],
                        "final_to_audio_delivery_seconds": (
                            audio["client_received_seconds"] - final["client_received_seconds"]),
                        "last_sample_to_audio_delivery_seconds": (
                            start + audio["client_received_seconds"] - last_sample_at),
                        "manual_endpoint_to_audio_delivery_seconds": (
                            start + audio["client_received_seconds"] - endpoint_at
                            if final["reason"] == "manual" else None),
                    })
            manual_times = [t["manual_endpoint_to_audio_delivery_seconds"] for t in phrase_timings
                            if t["manual_endpoint_to_audio_delivery_seconds"] is not None]
            for event in event_trace:
                for stage in stages:
                    if stage in event:
                        stages[stage].append(event[stage])
            identities = {(e["session"], e["phrase_id"]) for e in finals}
            duplicates += len(finals) - len(identities)
            partials += sum(e["type"] == "partial" for e in event_trace)
            processing.extend(e["processing_seconds"] for e in event_trace if "processing_seconds" in e)
            base = f"http://{parsed.netloc}"
            for audio in audio_events.values():
                payload = await asyncio.to_thread(lambda: urllib.request.urlopen(base + audio["url"], timeout=10).read())
                with wave.open(io.BytesIO(payload), "rb") as wav:
                    pcm = wav.readframes(wav.getnframes())
                    valid = wav.getnframes() > 0 and wav.getsampwidth() == 2 and wav.getnchannels() == 1
                    nonzero = bool(np.frombuffer(pcm, dtype=np.int16).any())
                if not valid or not nonzero:
                    raise ValueError("Invalid or all-zero speech audio")
                if play:
                    import winsound
                    await asyncio.to_thread(winsound.PlaySound, payload, winsound.SND_MEMORY)
                await ws.send(json.dumps({"type": "audio_ack", "session": audio["session"], "phrase_id": audio["phrase_id"]}))
            results.append({"cycle": cycle, "mode": contract["mode"], "final_text": " ".join(e["text"] for e in finals if e["text"]),
                "final_events": len(finals), "audio_count": len(audio_events), "audio_valid": bool(audio_events),
                "audio_nonzero": bool(audio_events),
                "synthesis_seconds": sum(e["synthesis_seconds"] for e in audio_events.values()),
                "endpoint_to_audio_delivery_seconds": max(manual_times) if manual_times else None,
                "last_sample_to_audio_delivery_seconds": max(
                    (t["last_sample_to_audio_delivery_seconds"] for t in phrase_timings), default=None),
                "phrase_timings": phrase_timings,
                "trace": event_trace})
            if len(results) > 1000:
                results.pop(0)
    return {"wall_seconds": time.monotonic() - startup, "paced": paced, "cycles": cycle,
            "mode": contract["mode"], "partial_events": partials, "duplicate_final_events": duplicates,
            "processing_p50_p95_seconds": np.quantile(processing, [.5, .95]).tolist(),
            "stage_p50_p95_seconds": {k: np.quantile(v, [.5, .95]).tolist() if v else None for k, v in stages.items()},
            "results": results, "speaker_api_playback_requested": play, "live_qualified": False,
            "limitations": ["Audio delivery is not measured physical audible onset.",
                            "Previously inspected training fixture; not development/test WER.",
                            "Fixed received-phrase window recomputation, not append-only transformer KV caching.",
                            "Per-phrase timings use client receipt clocks, not device or physical speaker onset.",
                            "Null endpoint latency means no audible manual-finalized phrase; early audio can precede the last sample."]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:8765/ws")
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--packet-size", type=int, default=128)
    parser.add_argument("--paced", action="store_true")
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--duration", type=float, default=0)
    parser.add_argument("--play", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.cycles < 1 or args.duration < 0:
        parser.error("Use positive cycles and nonnegative duration")
    if args.report.exists():
        parser.error("Preserve previous reports; use a new path")
    report = asyncio.run(run(args.url, json.loads(args.fixture.read_text()), args.packet_size,
                             args.paced, args.cycles, args.duration, args.play))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"cycles": report["cycles"], "wall_seconds": report["wall_seconds"],
                      "last_final_text": report["results"][-1]["final_text"],
                      "duplicates": report["duplicate_final_events"]}))


if __name__ == "__main__":
    main()
