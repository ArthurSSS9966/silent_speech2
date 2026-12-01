"""Opt-in, paired CPU comparison on confirmed development prefixes; never serves a product."""
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import tempfile
import time
from typing import Iterator, Callable
from urllib import request
import zipfile

import psutil

from assistant_ab import ROOT, NoRedirect, freeze, read, write
from book_prefix_pair import GATE, PROTOCOL, digest, ledger, prefix
from confirmed_text_eval import CFG, OwnedServer
from typed_runtime_crosscheck import ARCHIVE, BIN, SENTINEL, checksum

BOOK = ROOT / "reports/book-prefix-os0g91gw"
TYPED = ROOT / "reports/typed-control-c9kd440l/suffix-j5yif84s"
LANES = {"source": "reference", "emg": "decoded"}
ARMS = ("default", "candidate")


def seal() -> dict:
    files = [PROTOCOL, GATE, CFG, BOOK/"protocol.json", BOOK/"trials.jsonl",
             BOOK/"transcripts.json", TYPED/"protocol.json", TYPED/"result.json", Path(__file__)]
    return {"freeze": freeze(), "files": {str(p.relative_to(ROOT)): digest(p) for p in files}}


def prepare(spec: dict) -> list[dict]:
    old = read(BOOK/"protocol.json")
    assert old["hashes"]["frozen"] == freeze() and old["scope"] == spec
    assert old["hashes"]["protocol"] == digest(PROTOCOL) and old["hashes"]["controller"] == digest(GATE)
    assert old["hashes"]["model"] == read(CFG)["digest"]
    tx = read(BOOK/"transcripts.json")
    assert [s["id"] for s in tx] == spec["ids"] == list(range(296,304))
    for s in tx:
        assert s["split"] in ("calibration", "confirmation")
        recorded = ROOT.parent/"Dataset/emg_data"/spec["session"]
        assert s["source_sha256"] == checksum(recorded/f"{s['id']}_emg.npy")
        assert s["metadata_sha256"] == checksum(recorded/f"{s['id']}_info.json")
    lanes = {}
    for name, field in LANES.items():
        events = [dict(schema=1, session=name, phrase_id=s["id"], revision=1, type="final",
                       text=s[field], speakable=not(s["abstained"] and name=="emg"),
                       abstained=s["abstained"] and name=="emg") for s in tx]
        lanes[name] = dict(zip(spec["ids"], ledger(events), strict=True))
    previous = [json.loads(line) for line in (BOOK/"trials.jsonl").read_text("utf-8").splitlines()]
    archived = {(r["id"],r["lane"]):r for r in previous if r["id"].startswith("structured-")}
    jobs = []
    for n, case in enumerate(spec["cases"]):
        for lane in (list(LANES) if n % 2 == 0 else list(reversed(LANES))):
            ids, prompt = prefix(lanes[lane], case["end"], case.get("ask", spec["natural"]))
            prior = archived["structured-"+case["id"], lane]
            assert ids and ids == prior["confirmed_ids"] and prompt == prior["prompt"]
            jobs.append(dict(case=case["id"], lane=lane, ids=ids, prompt=prompt))
    assert len(jobs) == len(archived) == 14
    return jobs


@contextmanager
def portable(out: Path, weights: str) -> Iterator[Callable]:
    path = Path(os.environ["OLLAMA_MODELS"])/"blobs"/("sha256-"+weights)
    assert checksum(path) == weights and checksum(BIN/"official-cpu.zip") == ARCHIVE
    with zipfile.ZipFile(BIN/"official-cpu.zip") as archive:
        for name in archive.namelist():
            if name.lower().endswith((".exe", ".dll")):
                assert checksum(BIN/"bin"/name) == hashlib.sha256(archive.read(name)).hexdigest()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
    http = request.build_opener(request.ProxyHandler({}), NoRedirect())

    def api(route: str, body: dict | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode()
        req = request.Request(f"http://127.0.0.1:{port}/{route}", data=data,
                              headers={"Content-Type":"application/json"})
        with http.open(req, timeout=240) as resp:
            return json.load(resp)

    args = [str(BIN/"bin/llama-server.exe"), "-m", str(path), "--alias", "local-gguf",
            "--offline", "--host", "127.0.0.1", "--port", str(port), "-ngl", "0", "-t", "2",
            "-tb", "2", "-c", "2048", "-np", "1", "--reasoning", "off"]
    with (out/"portable.log").open("xb") as log:
        p = subprocess.Popen(args, cwd=BIN/"bin", stdout=log, stderr=log,
                             creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        try:
            for _ in range(180):
                if p.poll() is not None:
                    raise RuntimeError("Private portable server exited")
                try:
                    if api("health").get("status") == "ok":
                        break
                except OSError:
                    pass
                time.sleep(.5)
            else:
                raise TimeoutError("Private portable server did not become ready")
            write(out/"portable.json", dict(pid=p.pid, build=api("props").get("build_info"), args=args))
            yield api
        finally:
            if p.poll() is None:
                p.terminate()
            p.wait(timeout=20)


def visible(content: str, finish: str) -> tuple[str, bool]:
    """Separate a usable final from JSON compliance without storing internal monologue."""
    if finish not in ("word","eos") or not content or "<think" in content.lower() or "</think" in content.lower():
        return "", False
    content = content.strip()
    if not content or len(content) > 1200:
        return "", False
    try:
        obj = json.loads(content)
    except ValueError:
        obj = None
    strict = isinstance(obj,dict) and set(obj)=={"reply"} and isinstance(obj["reply"],str)
    if strict:
        answer = obj["reply"].strip()
        return (answer, True) if 0 < len(answer) <= 600 and not any(c in answer for c in "<>") else ("", False)
    if content.startswith("```") and content.endswith("```"):
        return visible(content.split("\n",1)[-1][:-3], finish)[0], False
    if any(c in content for c in "<>{}") or len(content)>600:
        return "", False
    return content, False


def run() -> None:
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    assert psutil.virtual_memory().available > 12 * 1024**3
    spec, candidate, cfg = read(PROTOCOL), read(TYPED/"protocol.json"), read(CFG)
    jobs, hashes = prepare(spec), seal()
    out = Path(tempfile.mkdtemp(prefix="book-adapter-",dir=ROOT/"reports"))
    write(out/"protocol.json", dict(hashes=hashes, jobs=jobs, args=candidate["params"],
          instruction=spec["instruction"], intervention="Validated portable raw greedy adapter vs baseline Ollama structured call; identical semantic messages, 128 generated tokens, same weights.",
          grading="Rate blind to arm on supplied prefix, not unavailable source truth. Direct or specifically targeted and grounded only; on EMG P1 ask amount; P3 give midnight with no follow-up; on EMG P5 retain midnight and ask amount. Label unsupported assertions or unnecessary follow-ups separately. No automatic promotion. One reused development scene."))
    print(out, flush=True)
    rows = []

    def save(job: dict, arm: str, answer: str, finish: str, strict: bool, started: float) -> None:
        row = dict(**job, arm=arm, answer=answer, finish=finish, strict_json=strict,
                   elapsed_s=round(time.perf_counter()-started,3))
        with (out/"rows.jsonl").open("a",encoding="utf-8") as log:
            log.write(json.dumps(row)+"\n")
        rows.append(row)
        print(arm, job["case"], job["lane"], finish, flush=True)

    with ExitStack() as stack:
        old = OwnedServer(stack,out,"baseline")
        assert old.models[cfg["model"]] == cfg["digest"]
        old.warm(cfg["model"])
        for job in jobs:
            started = time.perf_counter()
            try:
                answer = old.ask(cfg["model"],spec["instruction"],{"input":job["prompt"]})
                finish = "stop"
            except (ValueError, KeyError) as exc:
                answer, finish = "", "invalid:"+type(exc).__name__
            old.check_cpu(cfg["model"])
            save(job,"default",answer,finish,finish=="stop",started)
    with portable(out,candidate["weights"]) as api:
        for job in jobs:
            started = time.perf_counter()
            messages = [{"role":"system","content":spec["instruction"]},{"role":"user","content":job["prompt"]}]
            prompt = api("apply-template", {"messages": messages})["prompt"].removeprefix(
                        f"<{SENTINEL}begin\u2581of\u2581sentence{SENTINEL}>")
            assert spec["instruction"] in prompt and job["prompt"] in prompt
            assert prompt.endswith(f"<{SENTINEL}Assistant{SENTINEL}>")
            res = api("completion",dict(prompt=prompt+candidate["suffix"],**candidate["params"]))
            answer, strict = visible(res["content"],res["stop_type"])
            save(job,"candidate",answer,res["stop_type"],strict,started)
    assert hashes == seal() and len(rows)==28
    pairs, key = [], {}
    for job in jobs:
        idx = job["case"]+"-"+job["lane"]
        arms = list(ARMS)
        random.SystemRandom().shuffle(arms)
        key[idx] = dict(zip("AB",arms))
        rr = {r["arm"]:r for r in rows if r["case"]==job["case"] and r["lane"]==job["lane"]}
        pairs.append(dict(id=idx, **{k:rr[a]["answer"] for k,a in key[idx].items()}))
    write(out/"blind.json",pairs)
    write(out/"key.json",key)


if __name__ == "__main__":
    run()
