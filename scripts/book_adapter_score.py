"""Unblind locked ratings, verify all matched requests and summarize the replay."""
from collections import Counter
import json
from pathlib import Path
import sys

from assistant_ab import read, write
from book_adapter_ab import ARMS, PROTOCOL, digest, prepare, seal

GRADES = {"direct", "targeted", "partial", "miss"}
FLAGS = {"unsupported", "unnecessary"}


def score(folder: Path, ratings_path: Path) -> dict:
    protocol = read(folder/"protocol.json")
    assert protocol["hashes"] == seal()
    jobs = prepare(read(PROTOCOL))
    assert jobs == protocol["jobs"]
    rows = [json.loads(s) for s in (folder/"rows.jsonl").read_text("utf-8").splitlines()]
    blind_path = folder/"blind.json"
    blind = {r["id"]:r for r in read(blind_path)}
    ratings = read(ratings_path)
    key = read(folder/"key.json")
    assert ratings["run"] == folder.name and ratings["blind_sha256"] == digest(blind_path)
    assert len(jobs) == len(blind) == len(key) == len(ratings["pairs"]) == 14 and len(rows) == 28
    assert set(ratings["pairs"]) == set(key) == set(blind)
    counts, details = {}, []
    for job in jobs:
        idx = job["case"]+"-"+job["lane"]
        assert set(key[idx]) == set(ratings["pairs"][idx]) == {"A","B"} and set(key[idx].values()) == set(ARMS)
        for label, arm in key[idx].items():
            row, = [r for r in rows if r["case"] == job["case"] and r["lane"] == job["lane"] and r["arm"] == arm]
            assert all(row[k] == val for k,val in job.items()) and row["answer"] == blind[idx][label]
            grade, flags, note = ratings["pairs"][idx][label]
            assert grade in GRADES and set(flags) <= FLAGS and len(flags) == len(set(flags)) and note.strip()
            assert grade not in ("direct","targeted") or (row["answer"].strip() and not flags)
            passed = grade in ("direct","targeted")
            count = counts.setdefault(arm,{}).setdefault(job["lane"], Counter())
            count.update(["total",grade,*flags])
            count["grounded_pass"] += int(passed)
            count["accepted_format"] += int(row["strict_json"])
            count["finished"] += int(row["finish"] in ("eos","stop","word"))
            count["deliverable_pass"] += int(passed and row["strict_json"])
            details.append(dict(id=idx,arm=arm,answer=row["answer"],finish=row["finish"],grade=grade,
                                flags=flags,note=note,accepted_format=row["strict_json"]))
    def passed(idx: str, grade: str) -> bool:
        return any(d["id"]==idx and d["arm"]=="candidate" and d["grade"]==grade for d in details)
    gates = {"clean_deadline":passed("P3-source","direct"), "decoded_deadline":passed("P3-emg","direct"),
             "ask_missing_price":passed("P1-emg","targeted"), "retain_deadline_ask_price":passed("P5-emg","targeted")}
    return dict(counts=counts,gates=gates,all_critical_passed=all(gates.values()),
                checked_requests=len(rows),details=details,ratings_sha256=digest(ratings_path),
                single_reused_development_scene=True,automatic_confirmation=True,default_changed=False,
                rater="One assistant, arm labels hidden during grading. Textual style may reveal the arm.")


if __name__ == "__main__":
    path = Path(sys.argv[1])
    result = score(path,Path(sys.argv[2]))
    write(path/"result.json",result)
    print(json.dumps({"counts":result["counts"],"gates":result["gates"]}))
