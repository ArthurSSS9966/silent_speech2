"""Measure causal/offline distribution change on declared training diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np

from mona_runtime.stream import CausalPreprocessor
from prepared_data import PreparedEMGDataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--diagnostic-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new report path")
    selected = {r["id"] for r in json.loads(args.diagnostic_report.read_text())["target_checks"]}
    data = PreparedEMGDataset(args.prepared, "train")
    rows = []
    for index, row in enumerate(data.rows):
        if row["id"] not in selected:
            continue
        offline = data[index]["raw_emg"].numpy()
        relative = Path(row["id"])
        raw = np.load(data.root / relative.parent / (relative.stem.removesuffix("_info") + "_emg.npy"), allow_pickle=False)
        causal = CausalPreprocessor().process(raw)[8:]
        count = min(len(offline), len(causal))
        a, b = offline[:count], causal[:count]
        rows.append({"id": row["id"], "compared_samples": count,
                     "rmse": float(np.sqrt(np.mean((a - b) ** 2))),
                     "correlation": float(np.corrcoef(a.ravel(), b.ravel())[0, 1])})
    args.output.write_text(json.dumps({"rows": rows, "equivalent": False,
        "scope": "Fixed legacy eight-sample crop offset removed; frequency-dependent causal delay not compensated. No heldout inference.",
        "decision": "Train/fine-tune a causal model; do not deploy the offline checkpoint under a relabeled frontend."}, indent=2))


if __name__ == "__main__":
    main()
