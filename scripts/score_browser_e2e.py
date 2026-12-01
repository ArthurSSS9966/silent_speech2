"""Check browser observations against fixed latency and frozen-output gates."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mona_runtime.assets import sha256


def summarize(root: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    protocol = manifest["protocol"]
    records = manifest["records"]
    prior = Path(protocol["paced_result"]).parent
    expected = {r["id"]: r["final_text"] for path in prior.glob("replay-*.json")
                for r in [json.loads(path.read_text())]}
    partials, finals, output_onsets, rows = [], [], [], []
    for index, record in enumerate(records):
        path = root / "observations" / f"{index:02d}.json"
        if not path.exists():
            continue
        obs = json.loads(path.read_text())
        end = obs["logical_endpoint_ms"]
        paints = [e for e in obs["text_paints"] if e["text_matches_dom"] and e.get("in_viewport")
                  and e["visibility"] == "visible"]
        final = [e for e in paints if e["type"] == "final"]
        playback = obs["playbacks"]
        errors = list(obs["errors"])
        packet_responses = []
        cursor = 0
        for seq, packet in enumerate(obs["packets"]):
            if packet["seq"] != seq or packet["start"] != cursor:
                errors.append("Input packet sequence/offset gap")
            cursor += packet["count"]
            covering = next((e for e in paints if e["type"] == "final" or (
                obs["started_ms"] + (8 + e["buffered_samples"] // 8 * 8 - 1) / 689.06 * 1000
                >= packet["source_end_ms"])), None)
            if covering is None:
                errors.append("No painted response for input packet")
                continue
            latency = (covering["visible_ms"] - packet["source_end_ms"]) / 1000
            packet_responses.append(dict(type=covering["type"], seconds=latency))
            if covering["type"] == "partial":
                partials.append(latency)
        if cursor != record["raw_samples"] or obs["raw_samples"] != record["raw_samples"]:
            errors.append("Input incomplete or changed")
        final_seconds = (final[0]["visible_ms"] - end) / 1000 if len(final) == 1 else None
        if final_seconds is not None:
            finals.append(final_seconds)
        onset = playback[0].get("output_estimate_ms") if len(playback) == 1 else None
        audio_seconds = (onset - end) / 1000 if onset is not None else None
        if audio_seconds is not None:
            output_onsets.append(audio_seconds)
        speech_ok = len(playback) == 1 and all(p.get("ended") and p.get("current_time", 0) > 0
            and not p.get("muted") and p.get("volume", 0) > 0 and p.get("context_state") == "running"
            and p.get("first_pcm_frame") is not None and p.get("output_estimate_ms") is not None for p in playback)
        final_events = [e for e in obs["events"] if e["type"] == "final"]
        audio_events = [e for e in obs["events"] if e["type"] == "audio"]
        identity = lambda e: (e.get("session"), e.get("phrase_id"))
        linked_audio = len(final_events) == len(audio_events) == len(playback) == 1 and (
            identity(final_events[0]) == identity(audio_events[0]) == identity(playback[0]))
        if not linked_audio:
            errors.append("Final text and audio/playback identities differ")
        if audio_seconds is not None and (not linked_audio or onset < audio_events[0]["received_ms"] or audio_seconds < 0):
            errors.append("Invalid audio output timing/order")
        rows.append(dict(id=record["id"], errors=errors, packets=len(obs["packets"]),
            response_packets=len(packet_responses), final_seconds=final_seconds, audio_output_seconds=audio_seconds,
            final_matches_frozen=len(final) == 1 and final[0]["text"] == expected[record["id"]],
            speech_rendered_and_completed=speech_ok, exactly_one_final_audio=len(final_events) == len(audio_events) == len(playback) == 1,
            packet_responses=packet_responses, observation_sha256=sha256(path)))
    quantile = lambda values: np.quantile(values, [.5, .95]).tolist() if values else None
    timing = dict(partial_visible_p50_p95=quantile(partials), final_visible_p50_p95=quantile(finals),
                  audio_output_p50_p95=quantile(output_onsets))
    gates = dict(complete_cohort=len(rows) == protocol["records"],
        partial_latency=bool(partials) and timing["partial_visible_p50_p95"][1] <= protocol["partial_p95_seconds"],
        final_latency=len(finals) == len(records) and timing["final_visible_p50_p95"][1] <= protocol["final_p95_seconds"],
        audio_latency=len(output_onsets) == len(records) and timing["audio_output_p50_p95"][1] <= protocol["audio_output_p95_seconds"],
        no_errors=len(rows) > 0 and all(not r["errors"] for r in rows),
        final_accuracy_parity=len(rows) > 0 and all(r["final_matches_frozen"] for r in rows),
        actual_playback=len(rows) > 0 and all(r["speech_rendered_and_completed"] for r in rows),
        exactly_one_final_audio=len(rows) > 0 and all(r["exactly_one_final_audio"] for r in rows),
        source_unchanged=all(sha256(Path(name)) == digest for name, digest in manifest["source_sha256"].items()),
        candidate_unchanged=sha256(Path(manifest["candidate"])) == manifest["candidate_sha256"])
    return dict(complete=len(rows) == len(records), passed=all(gates.values()), gates=gates,
        latency=timing, rows=rows, candidate_sha256=manifest["candidate_sha256"],
        manifest_sha256=sha256(root / "manifest.json"), evaluator_sha256=sha256(Path(__file__)),
        limitations=["Reused20developmentrecords and manual recording endpoint, not independent/live acquisition",
        "Audio onset is first nonzero PCM mapped to browser output-device clock, not microphone/speaker acoustic onset",
        "Visible text timestamp is two animation frames after DOM update, a conservative paint proxy",
        "Current release remains unchanged; no physical EMG device qualification"],
        test_access=False, training_launched=False, live_qualified=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("prepared/browser-e2e-20261026-v1"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve prior evaluation")
    result = summarize(args.root)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps({k: result[k] for k in ("complete", "passed", "gates", "latency")}))


if __name__ == "__main__":
    main()
