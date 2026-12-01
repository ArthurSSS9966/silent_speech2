"""Unblind locked source-intent ratings and independently verify the request ledger."""
from collections import Counter
import json
from pathlib import Path
import sys

from assistant_ab import read, write


def summarize(folder: Path, ratings: dict) -> dict:
    protocol=read(folder/"protocol.json")["scope"]
    transcripts=read(folder/"transcripts.json")
    cases={c["id"]:c for c in protocol["cases"]}
    key=read(folder/"key.json")
    rows=[json.loads(s) for s in (folder/"trials.jsonl").read_text(encoding="utf-8").splitlines()]
    assert ratings["run"]==folder.name and set(key)==set(ratings["pairs"])
    counts,paired,finish={}, {}, Counter()
    unique=set()
    for r in rows:
        name,lane=r["id"],r["lane"]
        assert (name,lane) not in unique
        unique.add((name,lane))
        mode,idx=name.rsplit("-",1)
        case=cases[idx]
        field="reference" if lane=="source" else "decoded"
        prefix=[s for s in transcripts if s["id"]<=case["end"] and not(lane=="emg" and s["abstained"])]
        if prefix and prefix[-1]["id"]==case["end"]:
            assert r["confirmed_ids"]==[s["id"] for s in prefix]
            payload,task=r["prompt"].removeprefix("Conversation so far:\n").rsplit("\n\nTask: ",1)
            assert payload.splitlines()==[f"{n}. {s[field]}" for n,s in enumerate(prefix,1)]
            assert task==case.get("ask",protocol["natural"])
        else:
            assert r["finish"]=="abstained-no-dispatch" and not r["prompt"]
        label,=[k for k,v in key[name].items() if v==lane]
        grade=ratings["pairs"][name][label]
        assert grade in ("direct","targeted","partial","miss")
        passed=grade in ("direct","targeted")
        group=counts.setdefault(mode,{}).setdefault(case["kind"],{}).setdefault(lane,Counter())
        group["total"]+=1
        group["passed"]+=int(passed)
        group[grade]+=1
        paired.setdefault(name,{})[lane]=grade
        finish[r["finish"]]+=1
    assert unique=={(k,v) for k in key for v in ("source","emg")}
    edits=sum(s["word_edits"] for s in transcripts)
    words=sum(s["reference_words"] for s in transcripts)
    return dict(paired=paired,counts=counts,finish=finish,word_edits=edits,reference_words=words,
                scene_wer=edits/words,checked_requests=len(unique),single_development_scene=True,
                automated_confirmation=True,defaults_changed=False,rater=ratings["rater"])


if __name__=="__main__":
    path=Path(sys.argv[1])
    result=summarize(path,read(Path(sys.argv[2])))
    write(path/"result.json",result)
    print(json.dumps(result,indent=2))
