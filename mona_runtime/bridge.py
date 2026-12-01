"""Host-side JSONL adapter boundary for a future vendor SDK or LSL process."""

import argparse
import asyncio
import json
from pathlib import Path
import sys
from urllib.parse import urlparse

import numpy as np
from websockets.asyncio.client import connect

from mona_runtime.input_contract import InputContract
from mona_runtime.stream import PacketCursor


async def bridge(contract: InputContract, source: object, url: str, log_path: Path,
                 capture: Path | None) -> None:
    if urlparse(url).hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Device data transport is loopback-only")
    cursor = PacketCursor(contract)
    blocks = []
    if log_path.exists() or (capture and (capture.exists() or capture.with_suffix(".json").exists())):
        raise ValueError("Preserve existing captures/logs")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    async with connect(url, max_size=2000000, max_queue=4) if capture is None else NullSocket() as ws:
        with log_path.open("x", encoding="utf-8") as log:
            if ws:
                await ws.send(json.dumps({"type": "start", "contract": contract.to_dict()}))
                event = json.loads(await ws.recv())
                if event.get("type") == "error":
                    raise RuntimeError(event["message"])
            while True:
                line = await asyncio.to_thread(source.readline, 256001)
                if not line:
                    break
                if len(line) > 256000:
                    raise ValueError("Adapter packet exceeds size bound")
                packet = json.loads(line)
                raw = cursor.accept(packet)
                log.write(json.dumps({"seq": packet["seq"], "start": packet["start"],
                    "timestamp": packet["timestamp"], "sample_count": len(raw)}) + "\n")
                if capture:
                    if cursor.sample > contract.sample_rate * 120:
                        raise ValueError("Capture exceeds 120 seconds; segment explicitly")
                    # Save device-native data; the cohort loader applies its recorded scale once.
                    blocks.append(np.asarray(packet["samples"], dtype=np.float32))
                else:
                    await ws.send(json.dumps({"type": "samples", **packet}))
                    while True:
                        event = json.loads(await asyncio.wait_for(ws.recv(), 40))
                        log.write(json.dumps(event) + "\n")
                        if event["type"] == "error":
                            raise RuntimeError(event["message"])
                        if event["type"] == "ack":
                            break
            if capture:
                if not blocks:
                    raise ValueError("No acquisition samples received")
                capture.parent.mkdir(parents=True, exist_ok=True)
                with capture.open("xb") as out:
                    np.save(out, np.concatenate(blocks), allow_pickle=False)
                capture.with_suffix(".json").write_text(json.dumps({"input_contract": contract.to_dict(),
                    "samples": cursor.sample, "scope": "Adapter capture; physical rate/quality not independently established"}, indent=2))
            elif ws:
                await ws.send(json.dumps({"type": "finalize"}))
                while True:
                    event = json.loads(await asyncio.wait_for(ws.recv(), 40))
                    log.write(json.dumps(event) + "\n")
                    if event["type"] in {"audio", "error"} or (event["type"] == "final" and not event.get("speakable")):
                        break


class NullSocket:
    async def __aenter__(self):
        return None

    async def __aexit__(self, *args):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--jsonl", default="-")
    parser.add_argument("--url", default="ws://127.0.0.1:8765/ws")
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--capture-only", type=Path)
    args = parser.parse_args()
    contract = InputContract(**json.loads(args.contract.read_text()))
    source = sys.stdin if args.jsonl == "-" else Path(args.jsonl).open(encoding="utf-8")
    try:
        asyncio.run(bridge(contract, source, args.url, args.log, args.capture_only))
    finally:
        if source is not sys.stdin:
            source.close()


if __name__ == "__main__":
    main()
