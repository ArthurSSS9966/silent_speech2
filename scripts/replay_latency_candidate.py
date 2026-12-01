"""Paced reference-free EMG producer, bounded queue and actual runtime response timing."""

import argparse
import json
from pathlib import Path
from queue import Queue
import sys
import threading
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mona_runtime.assets import sha256
from mona_runtime.engine import InferenceEngine, StreamSession
from mona_runtime.input_contract import InputContract
from mona_runtime.latency_runtime import create_latency_bundle
from mona_runtime.error_analysis import align_errors
from scripts.diagnose_paper_model import emit, read_json
from scripts.run_paper_reproduction import write_json
from scripts.validate_latency import raw_signal


def now() -> float:
    return time.monotonic_ns() / 1e9


def paced(engine: InferenceEngine, entry: dict, raw: np.ndarray, packet_size: int = 50,
          queue_packets: int = 8) -> dict:
    """Measure response to EACH input packet, not only freshness of sparse events."""
    contract = InputContract(preprocessing=engine.bundle["input_preprocessing"])
    session = StreamSession(engine, contract)
    queue: Queue = Queue(maxsize=queue_packets)
    start = now() + .05
    producer = dict(max_queue=0, producer_lateness=[], drops=0)
    events, packet_ends = [], []
    processing = 0.0
    failures = []

    def capture() -> None:
        try:
            for offset in range(0, len(raw), packet_size):
                values = raw[offset:offset + packet_size]
                due = start + (offset + len(values) - 1) / 1000
                time.sleep(max(0, due - now()))
                producer["producer_lateness"].append(max(0, now() - due))
                # Blocking backpressure is recorded as lateness on the next
                # logical source deadline; no samples are silently discarded.
                queue.put((offset, values), timeout=5)
                producer["max_queue"] = max(producer["max_queue"], queue.qsize())
        except Exception as error:
            failures.append(repr(error))
        finally:
            queue.put(None)

    worker = threading.Thread(target=capture, daemon=True)
    worker.start()
    while True:
        item = queue.get(timeout=10)
        if item is None:
            break
        offset, values = item
        packet_ends.append((offset + len(values) - 1) / 1000)
        before = time.perf_counter()
        result = session.feed(dict(schema=1, seq=offset // packet_size, start=offset,
                                   timestamp=offset / 1000, samples=values))
        processing += time.perf_counter() - before
        for event in result:
            event["available_seconds"] = event["server_event_ns"] / 1e9 - start
            event["represented_source_seconds"] = (8 + event["buffered_samples"] // 8 * 8 - 1) / 689.06
            events.append(event)
    worker.join(timeout=1)
    if failures or worker.is_alive():
        raise RuntimeError(f"Producer failed: {failures}")
    endpoint = start + (len(raw) - 1) / 1000
    before = time.perf_counter()
    final = session.finalize_events()
    processing += time.perf_counter() - before
    for event in final:
        event["available_seconds"] = event["server_event_ns"] / 1e9 - start
        event["represented_source_seconds"] = (8 + event["buffered_samples"] // 8 * 8 - 1) / 689.06
        events.append(event)
    partials = [e for e in events if e["type"] == "partial"]
    finals = [e for e in events if e["type"] == "final"]
    if len(finals) != 1:
        raise ValueError("Replay cohort must fit one complete phrase; do not truncate targets")
    response = []
    # A final response covers the true endpoint, including the incomplete last
    # stride; partial responses cover only their actually modelled source prefix.
    for end in packet_ends:
        next_event = next((e for e in events if e["type"] == "final" or e["represented_source_seconds"] >= end), None)
        if next_event is not None:
            response.append(dict(packet_end_seconds=end, type=next_event["type"],
                                 latency_seconds=next_event["available_seconds"] - end))
    partial_response = [r["latency_seconds"] for r in response if r["type"] == "partial"]
    # Score only after inference; references never enter either runtime stage.
    reference = entry["text"].lower()
    from source_components import text_transform
    codec = text_transform()
    reference = codec.clean_text(reference).split()
    hypothesis = codec.clean_text(finals[0]["text"].lower()).split()
    last_partial = codec.clean_text(partials[-1]["text"].lower()).split() if partials else []
    final_error = align_errors(reference, hypothesis)
    partial_error = align_errors(reference, last_partial)
    return dict(id=entry["id"], split=entry["split"], raw_samples=len(raw), events=events,
                packet_responses=response, partial_response_seconds=partial_response,
                update_gaps=np.diff([e["available_seconds"] for e in partials]).tolist(),
                first_nonempty_seconds=next((e["available_seconds"] for e in partials if e["text"]), None),
                final_response_seconds=finals[0]["server_event_ns"] / 1e9 - endpoint,
                model_seconds=[e.get("model_seconds", 0) for e in events],
                beam_seconds=[e.get("beam_seconds", 0) for e in events],
                processing_seconds=processing, compute_rtf=processing / (len(raw) / 1000),
                final_text=finals[0]["text"], hypothesis_text=" ".join(hypothesis),
                word_edits=final_error["edits"], words=len(reference),
                last_partial_word_edits=partial_error["edits"],
                revisions=sum(a["text"] != b["text"] for a, b in zip(partials, partials[1:])),
                duplicate_finals=len(finals) - len({(e["session"], e["phrase_id"]) for e in finals}), **producer)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=Path("configs/latency-replay-v1.json"))
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve all previous candidates")
    protocol = read_json(args.protocol)
    if (protocol["test_access"] or protocol["training_allowed"] or protocol["live_qualified"]
            or protocol["partial_beam"] != 10 or protocol["final_beam"] != 150
            or protocol["packet_samples"] != 50 or protocol["queue_packets"] != 8
            or protocol["records_per_slice"] != 10 or protocol["maximum_raw_samples"] != 16000):
        parser.error("Only the declared development replay protocol is supported")
    import torch
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=False)
    bundle = create_latency_bundle(Path(protocol["baseline_bundle"]),
                                   args.selection, args.confirmation, args.output / "release",
                                   protocol["hop_samples"])
    engine = InferenceEngine(bundle, "cuda")
    index = read_json(Path("prepared/paper-diagnostics-20261026-v2/index.json"))
    manifest = read_json(Path("prepared/mona-data-v1/manifest.json"))
    import os
    root = Path(os.environ.get("MONA_EMG_ROOT", manifest["emg_root"]))
    selected = []
    expected = {r["id"]: r["hypothesis_text"] for path in (args.selection, args.confirmation)
                for r in read_json(path.parent / "rows.json")["rows"]}
    for split in ("calibration", "confirmation"):
        candidates = sorted([r for r in index["records"] if r["split"] == split
                             and r["raw_samples"] <= protocol["maximum_raw_samples"]],
                            key=lambda r: (r["raw_samples"], r["id"]))
        selected.extend(candidates[int(i)] for i in np.linspace(
            0, len(candidates) - 1, protocol["records_per_slice"]))
    results = []
    for entry in selected:
        result = paced(engine, entry, raw_signal(entry, root), protocol["packet_samples"],
                       protocol["queue_packets"])
        result["final_matches_accuracy_validation"] = result["hypothesis_text"] == expected[entry["id"]]
        results.append(result)
        write_json(args.output / f"replay-{len(results):02d}.json", result)
        emit("paced_replay", completed=len(results), total=len(selected), id=entry["id"],
             final_seconds=result["final_response_seconds"], compute_rtf=result["compute_rtf"])
    partial = [v for r in results for v in r["partial_response_seconds"]]
    gaps = [v for r in results for v in r["update_gaps"]]
    final = [r["final_response_seconds"] for r in results]
    total_processing = sum(r["processing_seconds"] for r in results)
    duration = sum(r["raw_samples"] / 1000 for r in results)
    latency = dict(partial_packet_response_p50_p95=np.quantile(partial, [.5, .95]).tolist(),
                   partial_update_gap_p50_p95=np.quantile(gaps, [.5, .95]).tolist(),
                   endpoint_to_final_p50_p95=np.quantile(final, [.5, .95]).tolist(),
                   compute_rtf=total_processing / duration, max_record_rtf=max(r["compute_rtf"] for r in results))
    gates = dict(partial_latency=latency["partial_packet_response_p50_p95"][1] <= protocol["partial_response_p95_seconds"],
                 partial_update_gap=latency["partial_update_gap_p50_p95"][1] <= protocol["partial_update_gap_p95_seconds"],
                 final_latency=latency["endpoint_to_final_p50_p95"][1] <= protocol["final_response_p95_seconds"],
                 compute_rtf=latency["compute_rtf"] <= protocol["compute_rtf"],
                 no_duplicate_finals=all(r["duplicate_finals"] == 0 for r in results),
                 final_matches_accuracy=all(r["final_matches_accuracy_validation"] for r in results),
                 no_drops=all(r["drops"] == 0 for r in results))
    write_json(args.output / "report.json", dict(complete=True, passed=all(gates.values()), gates=gates,
               latency=latency, cohort=[r["id"] for r in results], health=engine.health(),
               final_wer=sum(r["word_edits"] for r in results) / sum(r["words"] for r in results),
               last_partial_full_reference_wer=sum(r["last_partial_word_edits"] for r in results) / sum(r["words"] for r in results),
               source_sha256=sha256(Path(__file__)), test_access=False, training_launched=False, live_qualified=False,
               protocol_sha256=sha256(args.protocol),
               limitations=["20duration-stratified reused-development recordings; not a population/hardware certificate",
                            "Direct runtime replay, not browser or measured physical audio onset",
                            "Latency anchors are logical input-packet end and manual recording endpoint, not semantic word onset",
                            "Partial beam10 output may revise and be less accurate; full-reference partial WER is coverage-biased",
                            "Model/decoder startup warmup occurs before input acceptance; startup is reported separately"]))
    emit("replay_complete", passed=all(gates.values()), gates=gates, latency=latency)


if __name__ == "__main__":
    main()
