"""Score continuous replay using fixed budgets and frozen development outputs."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mona_runtime.assets import sha256


def summarize(root: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    run = json.loads((root / "run.json").read_text())
    protocol = manifest["protocol"]
    latest = protocol.get("speech_policy") == "latest"
    observations = {}
    partials, finals, onsets, rows, lateness = [], [], [], [], []
    source_samples, source_packets = 0, 0
    for i in range(run["records"]):
        path = root / "observations" / f"{i:04d}.json"
        if not path.exists():
            continue
        obs = json.loads(path.read_text())
        observations[i] = obs
        record = manifest["records"][i % len(manifest["records"]) ]
        issues = list(obs["errors"])
        paints = [e for e in obs["text_paints"] if e["text_matches_dom"]
                  and e["in_viewport"] and e["visibility"] == "visible"]
        final = [e for e in paints if e["type"] == "final"]
        final_events = [e for e in obs["events"] if e["type"] == "final"]
        audio_events = [e for e in obs["events"] if e["type"] == "audio"]
        playback = obs["playbacks"]
        cursor = 0
        for j, packet in enumerate(obs["packets"]):
            if packet["start"] != cursor or packet["seq"] != source_packets+j:
                issues.append("Input gap or duplicate")
            cursor += packet["count"]
            lateness.append((packet["sent_ms"]-packet["source_end_ms"])/1000)
            covering = next((e for e in paints if e["type"] == "final" or (
                obs["started_ms"] + (8+e["buffered_samples"]//8*8-1)/689.06*1000
                >= packet["source_end_ms"])), None)
            if covering is None:
                issues.append("No visible covering response")
            elif covering["type"] == "partial":
                partials.append((covering["visible_ms"]-packet["source_end_ms"])/1000)
        acks = [e for e in obs["acks"] if e["command"] == "samples"]
        if [e["seq"] for e in acks] != [e["seq"] for e in obs["packets"]]:
            issues.append("Missing or duplicate sample ACK")
        if len([e for e in obs["acks"] if e["command"] == "finalize"]) != 1:
            issues.append("Missing or duplicate finalization ACK")
        if (cursor != record["raw_samples"] or obs["raw_samples"] != cursor
                or obs["server_start_sample"] != source_samples
                or obs["recording_index"] != i % len(manifest["records"])):
            issues.append("Input incomplete or cohort/order changed")
        source_samples += cursor
        source_packets += len(obs["packets"])
        endpoint = obs["logical_endpoint_ms"]
        final_delay = (final[0]["visible_ms"]-endpoint)/1000 if len(final) == 1 else None
        onset = playback[0].get("output_estimate_ms") if len(playback) == 1 else None
        audio_delay = (onset-endpoint)/1000 if onset is not None else None
        if final_delay is not None:
            finals.append(final_delay)
        if audio_delay is not None:
            onsets.append(audio_delay)
        identity = lambda e: (e.get("session"), e.get("phrase_id"))
        linked = len(final_events) == len(audio_events) == len(playback) == 1 and (
            identity(final_events[0]) == identity(audio_events[0]) == identity(playback[0])
            == (obs["session"], i))
        terminal = lambda p: p.get("ended") or (latest and
            p.get("interruption", {}).get("reason") == "superseded" and
            p["interruption"].get("next_session") == obs["session"] and
            p["interruption"].get("next_phrase_id", -1)>i)
        speech = linked and all(terminal(p) and p.get("current_time", 0)>0
            and not p.get("muted") and p.get("volume", 0)>0 and p.get("context_state")=="running"
            and p.get("first_pcm_frame") is not None and p.get("output_estimate_ms") is not None
            for p in playback)
        if audio_delay is not None and (not linked or audio_delay<0 or onset<audio_events[0]["received_ms"]):
            issues.append("Invalid audio output clock/order")
        rows.append({"iteration": i, "id": record["id"], "errors": issues,
                     "final_seconds": final_delay, "audio_output_seconds": audio_delay,
                     "parity": len(final)==1 and final[0]["text"]==record["expected_text"],
                     "linked_once": linked, "playback_terminal_valid": speech,
                     "playback_completed": len(playback)==1 and bool(playback[0].get("ended")),
                     "interrupted": len(playback)==1 and bool(playback[0].get("interruption")),
                     "observation_sha256": sha256(path)})
    interruption_errors = []
    for i, obs in observations.items():
        for playback in obs["playbacks"]:
            reason = playback.get("interruption")
            if not reason:
                continue
            target = observations.get(reason.get("next_phrase_id"), {})
            target_final = [e for e in target.get("events", []) if e["type"]=="final"]
            if (not latest or reason.get("reason")!="superseded" or len(target_final)!=1
                    or not 0 <= playback["interrupted_ms"]-target_final[0]["received_ms"] <= 100):
                interruption_errors.append(i)
    quantile = lambda x: np.quantile(x, [.5, .95, 1]).tolist() if x else None
    timing = {"partial_visible_p50_p95_max": quantile(partials),
              "final_visible_p50_p95_max": quantile(finals),
              "audio_output_p50_p95_max": quantile(onsets),
              "producer_lateness_p50_p95_max": quantile(lateness)}
    gauges = run["gauges"]
    count = run["records"]
    duration = ((run.get("input_finished_ms") or run["finished_ms"])-run["started_ms"])/1000
    gates = {
        "complete": run["complete"] and len(rows)==count==run["saved"] and count>0,
        "duration": duration >= protocol["duration_seconds"],
        "no_errors": not run["errors"] and bool(rows) and all(not r["errors"] for r in rows),
        "final_parity": bool(rows) and all(r["parity"] for r in rows),
        "exactly_once_playback": bool(rows) and all(r["linked_once"] and r["playback_terminal_valid"] for r in rows),
        "authorized_interruptions": not interruption_errors,
        "partial_latency": bool(partials) and np.quantile(partials,.95)<=protocol["partial_p95_seconds"],
        "final_latency": len(finals)==count and count>0 and np.quantile(finals,.95)<=protocol["final_p95_seconds"],
        "audio_latency": len(onsets)==count and count>0 and np.quantile(onsets,.95)<=protocol["audio_output_p95_seconds"],
        "producer_clock": bool(lateness) and max(lateness)<=protocol["producer_lateness_seconds"],
        "bounded_backlog": bool(gauges) and run["pending_commands"]==0 and all(
            g["pending_packets"]<=protocol["max_pending_packets"]
            and g["playback_queue"]<=protocol["max_playback_queue"] for g in gauges),
        "page_visible": bool(gauges) and all(g["visibility"]=="visible" for g in gauges),
        "source_unchanged": all(sha256(Path(p))==h for p,h in manifest["protected"].items()),
    }
    return {"passed": all(gates.values()), "gates": {k:bool(v) for k,v in gates.items()},
            "records": count, "source_samples": source_samples, "source_packets": source_packets,
            "input_duration_seconds": duration, "latency": timing,
            "max_pending_packets": max((g["pending_packets"] for g in gauges), default=0),
            "max_playback_queue": max((g["playback_queue"] for g in gauges), default=0),
            "speech_policy": protocol.get("speech_policy", "ordered"),
            "completed_playbacks": sum(r["playback_completed"] for r in rows),
            "interrupted_playbacks": sum(r["interrupted"] for r in rows),
            "interruption_errors": interruption_errors,
            "rows": rows, "manifest_sha256": sha256(root/"manifest.json"),
            "run_sha256": sha256(root/"run.json"), "default_replacement": False,
            "limitations": ["Repeated development inputs and manual endpoints; not independent accuracy",
                "Audio onset uses nonzero PCM and browser output clock, not physical acoustic measurement",
                "No real EMG hardware qualification; candidate remains opt-in"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.root)
    with (args.root/"result.json").open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in {"rows"}}))
