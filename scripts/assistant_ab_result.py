"""Join blinded ratings and paired headset measurements without rewriting run evidence."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from assistant_ab import CONFIG, freeze, read, write


def summarize(folder: Path, ratings: Path) -> dict:
    cfg = read(CONFIG)
    assert read(folder / "freeze.json") == freeze()
    assert all(read(folder / f"{s}-complete.json")["completed"] for s in ("quality", "replay"))
    labels, scored = read(folder / "key.json"), read(ratings)
    assert scored["run"] == folder.name
    base, candidate = cfg["models"]
    scores, paired, mics = {}, defaultdict(list), []
    for model in cfg["models"]:
        natural = behavior = 0
        full = {"direct": 0, "recoverable": 0, "clarify": 0}
        for case in cfg["cases"]:
            i = case["id"]
            label, = [label for label, assigned in labels[i].items() if assigned == model]
            n, b = scored["ratings"][i][label]
            natural += n
            behavior += b
            full[case["kind"]] += int(b == 2)
        scores[model] = dict(naturalness_out_of_20=natural, behavior_out_of_20=behavior, full=full)
    for seq in range(8):
        row = read(folder / f"replay-{seq}.json")
        assert row["drained"] and 0 < row["confirm_to_dac_lower_s"] <= row["confirm_to_dac_upper_s"]
        m = row["model"]
        paired[m, row["fixture"]].append(row["confirm_to_dac_upper_s"])
        mic_path = folder / f"mic-{seq}.json"
        mic = read(mic_path) if mic_path.exists() else {"valid": False, "reason": "not_measured"}
        lag = mic.get("lag_after_dac_s")
        mics.append(dict(seq=seq, model=m, valid=mic["valid"], reason=mic["reason"],
                         confirm_to_acoustic_s=row["confirm_to_dac_upper_s"]+lag if mic["valid"] else None))
    for m in (base, candidate):
        assert all(len(paired[m, i]) == 2 for i in (0, 1))
        scores[m].update(dac_per_fixture_s=[paired[m, 0], paired[m, 1]],
                         dac_median_s=median(paired[m, 0]+paired[m, 1]))
    paired_gain = median(1-y/x for i in (0, 1) for x, y in zip(paired[base, i], paired[candidate, i]))
    gates = {"higher_naturalness": scores[candidate]["naturalness_out_of_20"] > scores[base]["naturalness_out_of_20"],
             "more_targeted_clarifications": scores[candidate]["full"]["clarify"] > scores[base]["full"]["clarify"],
             "direct_and_recovery_noninferior": all(scores[candidate]["full"][k] >= scores[base]["full"][k]
                                                     for k in ("direct", "recoverable")),
             "both_recordings_faster": all(median(paired[candidate, i]) < median(paired[base, i]) for i in (0, 1)),
             "paired_gain_at_least_20pct": paired_gain >= .20, "all_physical_onsets_verified": all(r["valid"] for r in mics)}
    return dict(scores=scores, paired_dac_gain=paired_gain, gates=gates, microphone=mics,
                judge=scored["judge"], mode="CPU FP32 final-only MONA, scripted confirmation, warm models",
                decision="No promotion; human listening and additional held-out questions required.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("ratings", type=Path)
    a = p.parse_args()
    result = summarize(a.folder, a.ratings)
    write(a.folder / "comparison.json", result)
    print(result)
