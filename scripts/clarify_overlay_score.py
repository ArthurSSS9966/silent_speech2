"""Summarize preregistered overlay checks, without counting unchanged bad answers as wins."""
from collections import Counter
import json
from pathlib import Path
import sys
from assistant_ab import read, write


def run(folder: Path, rating: Path) -> None:
    data, key = read(rating), read(folder/"key.json")
    turns = {t["id"]:t for t in (json.loads(line) for line in (folder/"turns.jsonl").read_text().splitlines())}
    assert set(data["rows"])==set(key)==set(turns) and len(key)==13
    assert data["run"]==folder.parent.name
    counts, guesses = {}, Counter()
    for arm in ("control","overlay"):
        by = Counter()
        for i,k in key.items():
            label, = [l for l,a in k.items() if a==arm]
            value = data["rows"][i][label]
            assert value in ("pass","fail","guess")
            group = {"H":"direct","J":"targeted"}.get(i[0],i)
            by[group] += int(value=="pass")
            if group=="targeted" and value=="guess":
                guesses[arm]+=1
        counts[arm]=by
    old,new=counts["control"],counts["overlay"]
    kept = all(t["control"]==t["reply"] for i,t in turns.items() if i.startswith("H"))
    assert all(t["after_confirm"]==1 and t["before_confirm"]==0 and not t["play"] for t in turns.values())
    clarified = new["targeted"]>=4 and new["targeted"]>old["targeted"] and kept and not guesses["overlay"]
    product = clarified and new["direct"]>=4 and new["Y1"]==1 and new["Y3"]==1
    result = dict(counts=counts, denominators=dict(direct=5,targeted=5,Y1=1,Y2=1,Y3=1),
                  direct_outputs_unchanged=kept,clarify_scope_pass=bool(clarified),general_dialogue_pass=bool(product),
                  ambiguous_confident_guess=dict(guesses),default_changed=False,confirmed_turns=len(turns),
                  Y1="actual WHAT FOR after bookmark suggestion",Y2="literal raw EMG return request",
                  Y3="scripted typed resolution after actual Y2 exchange",rater=data["rater"])
    write(folder/"result.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
