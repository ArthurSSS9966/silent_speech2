"""CPU-only matched SAPI benchmark on already decoded development utterances."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mona_runtime.persistent_tts import PersistentSapiTTS
from mona_runtime.tts import LocalTTS


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    point = (len(ordered) - 1) * p
    lo = int(point)
    return ordered[lo] + (ordered[min(lo + 1, len(ordered) - 1)] - ordered[lo]) * (point - lo)


def pcm_signature(path: Path) -> tuple:
    with wave.open(str(path), "rb") as audio:
        pcm = audio.readframes(audio.getnframes())
        if not pcm or not any(pcm):
            raise ValueError("Empty/silent PCM output")
        return (audio.getframerate(), audio.getnchannels(), audio.getsampwidth(),
                audio.getnframes(), hashlib.sha256(pcm).hexdigest())


def benchmark(source: Path, output: Path, repeats: int = 3) -> dict:
    if not 1 <= repeats <= 5:
        raise ValueError("Repetitions must be 1..5")
    report_path = source / "result-v2.json"
    report = json.loads(report_path.read_text())
    if report.get("passed") is not True or len(report["rows"]) != 20:
        raise ValueError("Require the frozen passed 20-record development replay")
    paths = [report_path, ROOT / "mona_runtime/tts.py", ROOT / "mona_runtime/service.py",
             ROOT / "mona_runtime/persistent_tts.py", ROOT / "mona_runtime/sapi_worker.ps1",
             Path(__file__), ROOT / "prepared/latency-paced-20261026-v1/release/bundle.json"]
    records = []
    for i, row in enumerate(report["rows"]):
        path = source / f"observations/{i:02d}.json"
        paths.append(path)
        observation = json.loads(path.read_text())
        finals = [e for e in observation["events"] if e["type"] == "final"]
        if len(finals) != 1 or not finals[0]["text"].strip() or not row["final_matches_frozen"]:
            raise ValueError("Missing frozen final text")
        audio = [e for e in observation["events"] if e["type"] == "audio"]
        records.append({"id": row["id"], "text": finals[0]["text"],
                        "historical_synthesis_seconds": audio[0]["synthesis_seconds"],
                        "historical_audio_output_seconds": row["audio_output_seconds"]})
    hashes = {str(p): sha(p) for p in paths}
    output.mkdir(parents=True, exist_ok=False)
    policy = {"records": 20, "repeats": repeats, "order": "alternating AB/BA by record and repetition",
              "maximum_warm_p95_seconds": 1.0, "minimum_p95_relative_reduction": 0.2,
              "exact_pcm_required": True, "default_replacement": False, "test_access": False,
              "training": False, "measurement": "synthesis only; not playback or end-to-end latency",
              "source_hashes": hashes}
    (output / "protocol.json").write_text(json.dumps(policy, indent=2))
    baseline = LocalTTS(output / "baseline")
    candidate = None
    rows = []
    try:
        candidate = PersistentSapiTTS(output / "candidate")
        # First synthesis is explicitly cold and excluded from warm statistics.
        cold = candidate.synthesize(records[0]["text"])
        cold_signature = pcm_signature(Path(cold["path"]))
        for repeat in range(repeats):
            for i, record in enumerate(records):
                result = {}
                order = ("baseline", "candidate") if (i + repeat) % 2 == 0 else ("candidate", "baseline")
                for name in order:
                    backend = baseline if name == "baseline" else candidate
                    started = time.perf_counter()
                    value = backend.synthesize(record["text"])
                    wall = time.perf_counter() - started
                    result[name] = {"wall_seconds": wall, "reported_seconds": value["synthesis_seconds"],
                                    "voice": value["voice"], "pcm": pcm_signature(Path(value["path"])),
                                    "worker_seconds": value.get("worker_synthesis_seconds")}
                row = {"id": record["id"], "repeat": repeat, "order": order, **result,
                       "pcm_equal": result["baseline"]["pcm"] == result["candidate"]["pcm"],
                       "voice_equal": result["baseline"]["voice"] == result["candidate"]["voice"]}
                rows.append(row)
                with (output / "rows.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row) + "\n")
                print(json.dumps({"completed": len(rows), "total": 20 * repeats}), flush=True)
        timing = {name: {"median": statistics.median(r[name]["wall_seconds"] for r in rows),
                         "p95": percentile([r[name]["wall_seconds"] for r in rows], .95),
                         "maximum": max(r[name]["wall_seconds"] for r in rows)}
                  for name in ("baseline", "candidate")}
        gates = {"complete": len(rows) == 20 * repeats,
                 "pcm_equal": all(r["pcm_equal"] for r in rows),
                 "voice_equal": all(r["voice_equal"] for r in rows),
                 "cold_pcm_equal": cold_signature == rows[0]["baseline"]["pcm"],
                 "p95_budget": timing["candidate"]["p95"] <= 1,
                 "p95_improves": timing["candidate"]["p95"] <= .8 * timing["baseline"]["p95"],
                 "source_unchanged": all(sha(Path(p)) == h for p, h in hashes.items())}
        result = {"passed": all(gates.values()), "gates": gates, "timing": timing,
                  "cold": {"startup_seconds": candidate.startup_seconds,
                           "first_synthesis_seconds": cold["synthesis_seconds"]},
                  "worker_pid": candidate.worker.process.pid, "records": records,
                  "scope": policy["measurement"], "default_replacement": False}
    except Exception as error:
        (output / "failure.json").write_text(json.dumps({"error": repr(error), "completed": len(rows)}))
        raise
    finally:
        if candidate is not None:
            candidate.close()
    result["worker_exited"] = candidate.worker.process.poll() is not None
    result["passed"] = result["passed"] and result["worker_exited"]
    (output / "result.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "prepared/browser-e2e-20261026-v2")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    result = benchmark(args.source.resolve(), args.output.resolve(), args.repeats)
    print(json.dumps({"passed": result["passed"], "timing": result["timing"]}))
    sys.exit(0 if result["passed"] else 1)
