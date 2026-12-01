"""Matched opt-in CPU trial, no audio imports or requests to remote providers."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess

from assistant_ab import CONFIG, ROOT, Server, freeze, read, write
from mona_runtime.confirmed_policy import choose, SYSTEM
import psutil

CFG = ROOT / "configs/confirmed-text-eval-v1.json"
GATE = ROOT / "scripts/confirmed_text_gate.cjs"


class OwnedServer(Server):
    def warm(self, model: str) -> None:
        super().warm(model)
        self.owned = psutil.Process(self.proc.pid).children(recursive=True)
        for child in self.owned:
            if child.is_running():
                child.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)

    def close(self) -> None:
        try:
            super().close()
        finally:
            # Only handle this private server's identified process creations.
            _, live = psutil.wait_procs(getattr(self, "owned", []), timeout=2)
            for child in live:
                if child.is_running():
                    child.terminate()
            psutil.wait_procs(live, timeout=5)


def call_plain(server: Server, model: str, q: str, history: list[dict]) -> tuple[str, str]:
    m = [{"role":"system","content":SYSTEM}]
    for t in history:
        m += [{"role":"user","content":t["question"]}, {"role":"assistant","content":t["answer"]}]
    m.append({"role":"user","content":q})
    res = server.api("chat", dict(model=model, messages=m, options=server.opts, stream=False,
                                  think=False, keep_alive="10m"))
    reason = res.get("done_reason", "unavailable")
    return (res["message"]["content"].strip() if res.get("done") and reason=="stop" else ""), reason


def evaluate(server: Server, cfg: dict, prior: str, event: dict, case: dict, arm: str) -> dict:
    history = case.get("history", [])
    with subprocess.Popen([shutil.which("node"), str(GATE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW) as node:
        def exchange(msg: dict) -> dict:
            node.stdin.write(json.dumps(msg)+"\n")
            node.stdin.flush()
            return json.loads(node.stdout.readline())
        try:
            assert exchange(dict(event=event, history=history)) == {"review":True,"calls":0}
            payload = exchange({"confirm":True})
            assert set(payload) == {"question","history"} and payload["question"] == event["text"]
            assert payload["history"] == [dict(question=q, answer=a) for q,a in history]
            q = payload["question"]
            if arm == "baseline":
                try:
                    raw = server.ask(cfg["model"], prior, {"input":q,"history":history})
                    answer, route, reason = raw, "model", "stop"
                except (ValueError, KeyError) as exc:
                    raw, answer, route, reason = "", "[No valid model reply]", "invalid", str(exc)
            else:
                raw, reason = call_plain(server, cfg["model"], q, payload["history"])
                answer, route = choose(q, payload["history"], raw)
            done = exchange({"answer":answer})
            assert done["calls"] == 1 and done["display"] == answer
            return dict(id=case["id"], arm=arm, text=q, history=history, route=route,
                        completion=reason, raw_reply=raw, reply=answer, request_id=done["requestId"],
                        before_confirm=0, after_confirm=1, play=False)
        finally:
            node.stdin.close()


def main(folder: Path) -> None:
    cfg, prior = read(CFG), read(CONFIG)["system"]
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    assert psutil.virtual_memory().available > 12*1024**3, "Insufficient free host RAM"
    assert read(folder/"freeze.json") == freeze()
    finals = {r["index"]:r["event"] for r in read(folder/"finals.json")}
    paths = [CFG, GATE, Path(__file__), ROOT/"mona_runtime/confirmed_policy.py",
             ROOT/"scripts/confirmed_text_capture.py", folder/"finals.json"]
    def hashes() -> dict:
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    sealed = hashes()
    write(folder/"protocol.json", {"hashes":sealed, "criteria":cfg["criteria"], "model":cfg["digest"]})
    cases = cfg["replays"] + cfg["cases"]
    outputs = {}
    with ExitStack() as stack:
        server = OwnedServer(stack, folder, "text")
        assert server.models[cfg["model"]] == cfg["digest"]
        server.warm(cfg["model"])
        for n, case in enumerate(cases):
            event = finals[case["idx"]] if "idx" in case else dict(
                schema=1,type="final",session="text-challenge",phrase_id=n+50,revision=1,
                text=case["q"],speakable=True,abstained=False)
            arms = ["baseline","candidate"] if n%2==0 else ["candidate","baseline"]
            for arm in arms:
                row = evaluate(server,cfg,prior,event,case,arm)
                outputs[case["id"],arm] = row["reply"]
                with (folder/"turns.jsonl").open("a",encoding="utf-8") as log:
                    log.write(json.dumps(row)+"\n")
            server.check_cpu(cfg["model"])
            print("Matched",case["id"],flush=True)
    blind, key = [], {}
    for case in cases:
        arms = ["baseline","candidate"]
        random.SystemRandom().shuffle(arms)
        key[case["id"]] = dict(zip("AB",arms))
        text = finals[case["idx"]]["text"] if "idx" in case else case["q"]
        blind.append(dict(id=case["id"],text=text,history=case.get("history",[]),rubric=case["rubric"],
                          **{k:outputs[case["id"],v] for k,v in key[case["id"]].items()}))
    assert hashes()==sealed and freeze()==read(folder/"freeze.json")
    write(folder/"blind.json",blind)
    write(folder/"key.json",key)
    print("All matched, text only:",len(cases), flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    main(p.parse_args().folder.resolve())
