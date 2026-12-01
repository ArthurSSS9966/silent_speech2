"""Two ancillary cases: a natural contextual EMG question and a clarification follow-up."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys

import psutil
from confirmed_text_eval import CFG, CONFIG, OwnedServer, evaluate, freeze, read, write


def run(folder: Path) -> None:
    assert read(folder/"freeze.json") == freeze() and (folder/"blind.json").is_file()
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    assert psutil.virtual_memory().available > 12*1024**3
    cfg, prior = read(CFG), read(CONFIG)["system"]
    originals = [json.loads(line) for line in (folder/"turns.jsonl").read_text().splitlines()]
    finals = {r["index"]:r["event"] for r in read(folder/"finals.json")}
    write(folder/"dialogue-plan.json", {
        "source":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "natural":"WHAT FOR after a scripted suggestion to use a bookmark. Answer directly: mark or find your place in a book.",
        "followup":"After each arm's actual R1 reply, a simulated user resolves the object and requests a note. Output a usable note to Pat asking for the book back; no further question except as the note itself.",
        "status":"Ancillary, not part of the prespecified primary gate"})
    rows = []
    with ExitStack() as stack:
        server = OwnedServer(stack, folder, "dialogue")
        assert server.models[cfg["model"]] == cfg["digest"]
        server.warm(cfg["model"])
        for arm in ["candidate","baseline"]:
            h = [["I keep losing my place in the book I'm reading.","Try using a bookmark."]]
            rows.append(evaluate(server, cfg, prior, finals[10], {"id":"natural", "history":h}, arm))
            first, = [r for r in originals if r["id"]=="R1" and r["arm"]==arm]
            h = [[first["text"], first["reply"]]]
            event = dict(schema=1,type="final",session="typed-repair",phrase_id=9,revision=1,
                         speakable=True,abstained=False,
                         text="By it I mean my book. Write a short note asking Pat to bring it back.")
            rows.append(evaluate(server, cfg, prior, event, {"id":"followup","history":h}, arm))
            server.check_cpu(cfg["model"])
    write(folder/"dialogue.json", rows)
    print(json.dumps(rows), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
