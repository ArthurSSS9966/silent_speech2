"""Warm fixed-padding/FP32 and dynamic/BF16 controls, with same-emission LM timing."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mona_runtime.low_latency import acoustic
from mona_runtime.native_lm import native_decoder
from scripts.diagnose_paper_model import decoder_context, emit
from scripts.run_paper_reproduction import write_json
from scripts.validate_latency import initialize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new report path")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    _, index, arrays, _, model = initialize(Path("configs/latency-validation-v2.json"))
    _, python_decoder, _, _ = decoder_context(index["tokens"], 150)
    native, _, pinned = native_decoder(Path("cmudict.txt"), Path("lm.binary"), index["tokens"],
                                       Path("kenlm/build/lib.win-amd64-cpython-310"), 150)
    entries = sorted([r for r in index["records"] if r["split"] == "calibration"
                      and r["raw_samples"] <= 16000], key=lambda r:r["raw_samples"])
    selected = [entries[i] for i in (0, len(entries) // 2, len(entries) - 1)]
    results = []
    for entry in selected:
        with np.load(Path("prepared/paper-diagnostics-20261026-v2") / entry["cache"], allow_pickle=False) as data:
            x = data["raw"]
        if not 8 <= len(x) <= 16384:
            raise ValueError("Profile requires a complete supported phrase; never truncate input")
        tensor = torch.from_numpy(x).cuda()
        padded = F.pad(tensor, (0, 0, 0, 16384 - len(x)))
        length = torch.tensor([len(x)], device="cuda")
        timings = dict(fixed_fp32=[], dynamic_bf16=[], python_beam150=[], native_beam150=[])
        value = torch.from_numpy(arrays[entry["id"]])[None].contiguous()
        for repeat in range(4):
            torch.cuda.synchronize()
            before = time.perf_counter()
            with torch.inference_mode():
                model(padded[None], length).cpu()
            fixed_seconds = time.perf_counter() - before
            _, dynamic_seconds = acoustic(model, x)
            before = time.perf_counter()
            original = python_decoder(value)[0]
            python_seconds = time.perf_counter() - before
            before = time.perf_counter()
            changed = native(value)[0]
            native_seconds = time.perf_counter() - before
            if repeat:
                for key, number in zip(timings, (fixed_seconds, dynamic_seconds, python_seconds, native_seconds)):
                    timings[key].append(number)
        results.append(dict(id=entry["id"], input_samples=len(x), timing_seconds=timings,
                            python_text=" ".join(original[0].words), native_text=" ".join(changed[0].words)))
        emit("warm_profile", **results[-1])
    write_json(args.output, dict(complete=True, rows=results, test_access=False, training_launched=False,
                                 limitations="Three fixed calibration lengths and3warm repeats; not population latency. Concurrent external GPU jobs were not stopped."))


if __name__ == "__main__":
    main()
