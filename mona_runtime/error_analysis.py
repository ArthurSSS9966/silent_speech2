"""Deterministic phoneme error decomposition for protected development diagnostics."""

from collections import Counter, defaultdict
from typing import Any

import numpy as np


def align_errors(reference: list[int], predicted: list[int]) -> dict[str, Any]:
    """Compute minimum edits with deterministic match/substitute/delete/insert ties."""
    cost = np.empty((len(reference) + 1, len(predicted) + 1), dtype=np.int32)
    cost[:, 0] = np.arange(len(reference) + 1)
    cost[0, :] = np.arange(len(predicted) + 1)
    for i, target in enumerate(reference, 1):
        for j, token in enumerate(predicted, 1):
            cost[i, j] = min(cost[i - 1, j - 1] + (target != token),
                             cost[i - 1, j] + 1, cost[i, j - 1] + 1)
    operations = []
    i, j = len(reference), len(predicted)
    while i or j:
        if i and j and cost[i, j] == cost[i - 1, j - 1] + (reference[i - 1] != predicted[j - 1]):
            operations.append(("match" if reference[i - 1] == predicted[j - 1] else "substitution",
                               reference[i - 1], predicted[j - 1]))
            i, j = i - 1, j - 1
        elif i and cost[i, j] == cost[i - 1, j] + 1:
            operations.append(("deletion", reference[i - 1], None))
            i -= 1
        else:
            operations.append(("insertion", None, predicted[j - 1]))
            j -= 1
    counts = Counter(op[0] for op in operations)
    return {"edits": int(cost[-1, -1]), "reference_phones": len(reference),
            "predicted_phones": len(predicted), "substitutions": counts["substitution"],
            "deletions": counts["deletion"], "insertions": counts["insertion"],
            "operations": list(reversed(operations))}


def greedy_ids(log_probs: np.ndarray, blank: int, blank_penalty: float = 0.0) -> list[int]:
    values = np.array(log_probs, dtype=np.float32, copy=True)
    values[:, blank] -= blank_penalty
    ids = values.argmax(-1)
    unique = ids[np.r_[True, ids[1:] != ids[:-1]]]
    return unique[unique != blank].tolist()


def summarize(rows: list[dict]) -> dict:
    names = ("edits", "reference_phones", "predicted_phones", "substitutions", "deletions", "insertions")
    counts = {name: sum(row[name] for row in rows) for name in names}
    return {**counts, "utterances": len(rows), "per": counts["edits"] / max(1, counts["reference_phones"]),
            "empty": sum(not row["predicted"] for row in rows),
            "unique_predictions": len({tuple(row["predicted"]) for row in rows})}


def breakdown(rows: list[dict]) -> dict:
    report = {"aggregate": summarize(rows)}
    for field in ("role", "session", "family", "length_bin"):
        groups = defaultdict(list)
        for row in rows:
            groups[row[field]].append(row)
        report["by_" + field] = {key: summarize(value) for key, value in sorted(groups.items())}
    return report
