"""Aggregate a single blinded rater's scores; report raw and replay tasks separately."""
import argparse
from collections import Counter
import json
from pathlib import Path

from assistant_ab import read, write


def score(folder: Path, ratings_path: Path) -> dict:
    ratings = read(ratings_path)
    assert ratings["run"] == folder.name
    key = read(folder/"key.json")
    turns = [json.loads(line) for line in (folder/"turns.jsonl").read_text().splitlines()]
    assert len(turns)==2*len(key) and set(key)==set(ratings["rows"])
    groups = {"D":"direct", "C":"clarify", "F":"followup", "R":"replay", "X":"context-replay"}
    summary = {}
    for arm in ("baseline","candidate"):
        hits, guesses, n = Counter(), Counter(), Counter()
        byroute = Counter()
        for i, labels in key.items():
            g = groups[i[0]]
            label, = [label for label,a in labels.items() if a==arm]
            code = ratings["rows"][i][label]
            assert code in ("pass","fail","guess")
            hits[g] += int(code=="pass")
            guesses[g] += int(code=="guess")
            n[g] += 1
            turn, = [t for t in turns if t["arm"]==arm and t["id"]==i]
            assert turn["before_confirm"]==0 and turn["after_confirm"]==1 and turn["play"] is False
            byroute[turn["route"]] += 1
        cnt = Counter(t["completion"] for t in turns if t["arm"]==arm)
        summary[arm] = dict(hits=hits, total=n, confident_errors=guesses, routes=byroute, finish=cnt)
    b,c = summary["baseline"]["hits"], summary["candidate"]["hits"]
    gates = dict(direct=c["direct"]>=4 and c["direct"]>=b["direct"],
                 clarify=c["clarify"]>=4 and c["clarify"]>b["clarify"], followup=c["followup"]==2,
                 literal_replay=c["replay"]>=3, contextual_replay=c["context-replay"]==2,
                 no_confident_guess=all(summary["candidate"]["confident_errors"][g]==0 for g in ("clarify","replay")))
    return dict(arms=summary, gates=gates, pilot_passed=all(gates.values()), confirmed_turns=len(turns),
                rater=ratings["rater"], promoted=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("ratings",type=Path)
    a=p.parse_args()
    result=score(a.folder,a.ratings)
    write(a.folder/"result.json",result)
    print(json.dumps(result,indent=2))
