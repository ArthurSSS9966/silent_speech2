"""Install a declared training diagnostic replay fixture with no reference text."""

import argparse
import json
from pathlib import Path
import numpy as np

from prepared_data import PreparedEMGDataset
from mona_runtime.stream import InputContract


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--smoke-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new fixture path")
    report = json.loads(args.smoke_report.read_text())
    ident = report["target_checks"][0]["id"]
    dataset = PreparedEMGDataset(args.prepared, "train")
    index = next(i for i, row in enumerate(dataset.rows) if row["id"] == ident)
    item = dataset[index]
    if args.raw:
        relative = Path(ident)
        raw_path = dataset.root / relative.parent / (relative.stem.removesuffix("_info") + "_emg.npy")
        samples = np.load(raw_path, allow_pickle=False).tolist()
        contract = InputContract()
    else:
        samples = item["raw_emg"].tolist()
        contract = InputContract(sample_rate=689.06, mode="prepared_replay",
                                 preprocessing="prepared-v1", units="prepared_normalized")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"contract": contract.to_dict(), "recording_id": ident,
        "samples": samples, "scope": "Previously inspected training diagnostic; not live input"}), encoding="utf-8")


if __name__ == "__main__":
    main()
