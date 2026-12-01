"""One fixed development EMG -> real service model -> local WAV diagnostic."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import wave

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mona_runtime.assets import sha256
from mona_runtime.engine import InferenceEngine, StreamSession
from mona_runtime.input_contract import InputContract
from mona_runtime.release import create_bundle
from mona_runtime.tts import LocalTTS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", type=Path, default=Path("prepared/frontend-decoding-20261026-v1/report.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve previous diagnostics")
    gate = json.loads(args.gate.read_text())
    index_path = Path("prepared/frontend-isolation-20261026-v1/index.json")
    index = json.loads(index_path.read_text())
    if (not gate["complete"] or not gate["passed"] or not all(gate["gates"].values())
            or gate["index_sha256"] != sha256(index_path)
            or gate["protocol_sha256"] != sha256(Path("configs/frontend-isolation-v1.json"))):
        raise ValueError("Fixed frontend development gates must pass before service smoke")
    for name, digest in {**index["protected_artifacts"], **index["source_sha256"]}.items():
        if sha256(Path(name)) != digest:
            raise ValueError(f"Validated input or implementation changed: {name}")
    checkpoint = Path("prepared/paper-diagnostics-20261026-v2/model.pt")
    if sha256(checkpoint) != index["standalone_sha256"]:
        raise ValueError("The frozen standalone checkpoint changed after validation")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 12 * 1024 ** 3:
        raise RuntimeError("CUDA service smoke requires at least 12 GiB free; do not stop other jobs")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=False)
    bundle = create_bundle(checkpoint,
                           args.output / "bundle", Path("cmudict.txt"), Path("lm.binary"),
                           "prepared-v1", 16384, Path("kenlm/build/lib.win-amd64-cpython-310"),
                           "buffered-offline-v1")
    engine = InferenceEngine(bundle, "cuda")
    entry = next(r for r in index["records"] if r["role"] == "dev"
                 and r["split"] == "calibration" and r["raw_samples"] <= 16000)
    manifest = json.loads(Path("prepared/mona-data-v1/manifest.json").read_text())
    root = Path(os.environ.get("MONA_EMG_ROOT", manifest["emg_root"]))
    relative = Path(entry["id"])
    path = root / relative.parent / (relative.stem.removesuffix("_info") + "_emg.npy")
    if sha256(path) != entry["source_emg_sha256"]:
        raise ValueError("Raw development sample changed")
    raw = np.load(path, allow_pickle=False)
    contract = InputContract(**json.loads(Path("configs/buffered-replay-contract-v1.json").read_text()))
    session = StreamSession(engine, contract, hop_samples=engine.window)
    events = []
    for start in range(0, len(raw), 100):
        events.extend(session.feed(dict(schema=1, seq=start // 100, start=start,
                                        timestamp=start / 1000, samples=raw[start:start + 100])))
    events.extend(session.finalize_events())
    finals = [e for e in events if e["type"] == "final"]
    if len(finals) != 1 or not finals[0]["speakable"]:
        raise ValueError("The fixed single-phrase service smoke did not yield speakable text")
    audio = LocalTTS(args.output / "audio").synthesize(finals[0]["text"])
    with wave.open(audio["path"], "rb") as wav:
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or not pcm.any():
            raise ValueError("Local TTS did not produce nonzero mono PCM16")
    report = dict(passed=True, created_utc=datetime.now(timezone.utc).isoformat(),
                  id=entry["id"], input_sha256=entry["source_emg_sha256"],
                  gate_sha256=sha256(args.gate), bundle=str(bundle), bundle_sha256=sha256(bundle),
                  selection="First calibration recording with prepared length <=16000; not selected by accuracy",
                  inference_input="Raw EMG only; no text, audio, labels or reference length",
                  health=engine.health(), precision="FP32/TF32 service, beam50", events=events, audio=audio,
                  reference_labels_used_for_inference=False, test_access=False, training_launched=False,
                  live_qualified=False, physical_playback=False,
                  source_sha256={p: sha256(Path(p)) for p in (
                      "mona_runtime/frontend.py", "mona_runtime/input_contract.py", "mona_runtime/engine.py",
                      "mona_runtime/release.py", "scripts/smoke_buffered_service.py")},
                  limitations=["One reused development recording, not service population accuracy",
                               "Direct session diagnostic, not paced WebSocket/hardware acquisition",
                               "Local WAV synthesis, not measured physical audible onset",
                               "No default release/bundle was replaced; device/live qualification remains false"])
    with (args.output / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(dict(passed=True, id=entry["id"], text=finals[0]["text"], audio=audio,
                         health=engine.health())), flush=True)


if __name__ == "__main__":
    main()
