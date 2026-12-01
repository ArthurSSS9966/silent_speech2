"""Capture four paced, development-only MONA finals without opening any audio device."""
import json
from pathlib import Path
import tempfile
import time

from assistant_ab import FIX, ROOT, freeze, read, write
from mona_runtime import assistant_replay_worker as w

INDICES = (0, 1, 10, 11)


def capture(engine: w.FinalCPU, row: dict, i: int) -> dict:
    path = FIX / "fixtures" / f"{i:02}.json"
    if row["split"] not in ("calibration", "confirmation") or w.digest(path) != row["fixture_sha256"]:
        raise ValueError("Unverified development fixture")
    f = read(path)
    contract = w.InputContract(**f["contract"])
    samples, size = f["samples"], f["packet_samples"]
    if f["recording_id"] != row["id"] or len(samples) != row["raw_samples"] or contract.mode != "replay":
        raise ValueError("Unexpected fixture identity or length")
    stream = w.StreamSession(engine, contract, "raw-replay", hop_samples=engine.window)
    stream.committer.phrase = i
    start = time.perf_counter()
    for seq, pos in enumerate(range(0, len(samples), size)):
        part = samples[pos:pos+size]
        time.sleep(max(0, start+(pos+len(part))/contract.sample_rate-time.perf_counter()))
        early = stream.feed(dict(schema=1, seq=seq, start=pos, timestamp=pos/contract.sample_rate, samples=part))
        if early:
            raise ValueError("Unexpected early event in final-only fixture")
    events = stream.finalize_events()
    if len(events) != 1 or events[0]["type"] != "final":
        raise ValueError("Expected exactly one final")
    return dict(index=i, split=row["split"], recording=row["id"], sha256=row["fixture_sha256"],
                duration_s=len(samples)/contract.sample_rate, event=events[0])


if __name__ == "__main__":
    w.torch.set_num_threads(2)
    w.torch.set_num_interop_threads(1)
    out = Path(tempfile.mkdtemp(prefix="confirmed-text-", dir=ROOT/"reports"))
    print(out, flush=True)
    identity = freeze()
    write(out/"freeze.json", identity)
    engine = w.FinalCPU()
    manifest = read(FIX/"manifest.json")
    rows = [capture(engine, manifest["records"][i], i) for i in INDICES]
    if identity != freeze():
        raise ValueError("Replay identity changed")
    write(out/"finals.json", rows)
    print(json.dumps([(r["index"], r["event"]["text"]) for r in rows]), flush=True)
