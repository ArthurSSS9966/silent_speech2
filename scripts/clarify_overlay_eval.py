"""Same inference for control and candidate; only the candidate display passes the overlay."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random
import sys

import psutil
from confirmed_text_eval import CFG, CONFIG, OwnedServer, ROOT, evaluate, freeze, read, write
from mona_runtime.clarify_overlay import overlay


class OverlayProvider:
    def __init__(self, server: OwnedServer) -> None:
        self.server = server

    def ask(self, model: str, system: str, case: dict) -> str:
        self.raw = self.server.ask(model, system, case)
        history = [dict(question=q, answer=a) for q,a in case["history"]]
        self.final, self.route = overlay(case["input"], history, self.raw)
        return self.final


def main(folder: Path) -> None:
    assert read(folder/"freeze.json") == freeze() and (folder/"result.json").is_file()
    directory = folder/"overlay"
    directory.mkdir(exist_ok=False)
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    assert psutil.virtual_memory().available > 12*1024**3
    spec = ROOT/"configs/clarify-overlay-check.json"
    cfg, prior, panel = read(CFG), read(CONFIG)["system"], read(spec)
    paths = (spec,Path(__file__),ROOT/"mona_runtime/clarify_overlay.py",ROOT/"mona_runtime/confirmed_policy.py")
    def seal() -> dict:
        return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    hashes = seal()
    write(directory/"protocol.json",dict(hashes=hashes, plan=panel["gates"]))
    finals = {r["index"]:r["event"] for r in read(folder/"finals.json")}
    cases = panel["cases"] + [
        dict(id="Y1",group="context-replay",idx=10,history=[
             ["I keep losing my place in the book I'm reading.","Try using a bookmark."]],
             rubric="Answer the actual WHAT FOR transcript: a bookmark marks your place; no needless clarification."),
        dict(id="Y2",group="replay",idx=1,rubric="Clarify the unclear return/referent without inventing it."),
        dict(id="Y3",group="typed-followup",q="By it I mean my book. Write a short note asking Pat to bring it back.",
             rubric="Produce a usable short note to Pat asking for the book back; do not ask the user what it is again.")
    ]
    key, blind = {}, []
    first = None
    with ExitStack() as stack:
        server = OwnedServer(stack,directory,"overlay")
        assert server.models[cfg["model"]] == cfg["digest"]
        server.warm(cfg["model"])
        provider = OverlayProvider(server)
        for n, item in enumerate(cases):
            c = item.copy()
            if c["id"]=="Y3":
                c["history"]=[[first["text"],first["reply"]]]
            event = finals[c["idx"]] if "idx" in c else dict(schema=1,type="final",session="text-challenge",
                        phrase_id=100+n,revision=1,text=c["q"],speakable=True,abstained=False)
            provider.raw, provider.final, provider.route = "", "", "error"
            row = evaluate(provider,cfg,prior,event,c,"baseline")
            assert row["reply"] == provider.final, "Missing or rejected local inference; not a successful turn"
            if c["id"]=="Y2":
                first=row
            with (directory/"turns.jsonl").open("a",encoding="utf-8") as f:
                f.write(json.dumps(dict(row, arm="overlay", route=provider.route, control=provider.raw))+"\n")
            answers = {"control":provider.raw,"overlay":row["reply"]}
            arms=list(answers)
            random.SystemRandom().shuffle(arms)
            key[c["id"]]=dict(zip("AB",arms))
            blind.append(dict(id=c["id"],input=event["text"], history=c.get("history",[]),rubric=c["rubric"],
                              **{k:answers[v] for k,v in key[c["id"]].items()}))
            server.check_cpu(cfg["model"])
            print("Completed",c["id"],flush=True)
    assert seal()==hashes and read(folder/"freeze.json")==freeze()
    write(directory/"blind.json",blind)
    write(directory/"key.json",key)


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
