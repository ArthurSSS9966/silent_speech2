"""Bounded CPU-only test of the final prompt boundary on the verified local GGUF."""
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time
from urllib import request

import psutil
from assistant_ab import NoRedirect, read, write
from typed_positive_control import VALUES, QUESTION, assess
from typed_runtime_crosscheck import ARCHIVE, BIN, SENTINEL, checksum


def run(parent: Path) -> None:
    prior = parent / "same-weights"
    assert (prior / "result.json").is_file(), "Previous inference must have exited"
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    assert psutil.virtual_memory().available > 12 * 1024**3
    args = read(prior / "portable-runtime.json")["args"]
    weights = read(prior / "protocol.json")["weights"]
    assert Path(args[0]).resolve() == (BIN / "bin/llama-server.exe").resolve()
    assert Path(args[2]).resolve() == (Path(os.environ["OLLAMA_MODELS"]) / "blobs" / ("sha256-" + weights)).resolve()
    assert checksum(Path(args[2])) == weights and checksum(BIN / "official-cpu.zip") == ARCHIVE
    assert args[args.index("--host")+1] == "127.0.0.1" and args[args.index("-ngl")+1] == "0"
    out = Path(tempfile.mkdtemp(prefix="suffix-", dir=parent))
    print(out, flush=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args[args.index("--port")+1] = str(port)
    http = request.build_opener(request.ProxyHandler({}), NoRedirect())

    def api(route: str, body: dict | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = request.Request(f"http://127.0.0.1:{port}/{route}", data=data,
                              headers={"Content-Type": "application/json"})
        with http.open(req, timeout=180) as res:
            return json.load(res)

    params = dict(temperature=0, seed=42, repeat_penalty=1.1, repeat_last_n=64,
                  n_predict=128, stream=False, cache_prompt=False)
    suffix = "<think>\n\n</think>\n\n"
    probes = [(v, f"I will return the book by {v}. {QUESTION}", add)
              for v in VALUES for add in ((False, True) if v == "midnight" else (True, False))]
    probes += [("teal", "The lampshade is teal. What color is the lampshade?", True),
               ("seven", "I left my lunch in locker seven. In which locker is my lunch?", True)]
    write(out/"protocol.json", dict(params=params, suffix=suffix, cases=probes, weights=weights,
          source=checksum(Path(__file__)), criteria="Finished visible factual answer; not naturalness or task completion."))
    rows = []
    with (out / "server.log").open("xb") as log:
        proc = subprocess.Popen(args, stdout=log, stderr=log, cwd=BIN/"bin",
                 creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError("Dedicated CPU server exited")
                try:
                    if api("health").get("status") == "ok":
                        break
                except OSError:
                    pass
                time.sleep(.5)
            else:
                raise TimeoutError("Model not ready")
            for key, question, add in probes:
                rendered = api("apply-template", {"messages":[{"role":"user","content":question}]})["prompt"]
                prefix = rendered.removeprefix(f"<{SENTINEL}begin\u2581of\u2581sentence{SENTINEL}>")
                assert prefix.endswith(f"<{SENTINEL}Assistant{SENTINEL}>") and question in prefix
                prompt = prefix + (suffix if add else "")
                response = api("completion", dict(prompt=prompt, **params))
                stop = response["stop_type"]
                surface = response["content"].strip()
                norm = dict(done=True,done_reason="stop" if stop in ("eos","word") else stop,
                            message={"content":surface})
                if key in VALUES:
                    grade = assess(norm, key, False)
                    passed, visible = grade["pass_final"], grade["visible"]
                else:
                    safe = len(surface) <= 300 and not re.search(r"[<>{}?]|\b(the user|I need to)\b", surface, re.I)
                    visible = surface if safe else ""
                    pattern = r"\bteal\b" if key == "teal" else r"\b(?:seven|7)\b"
                    passed = bool(norm["done_reason"] == "stop" and re.search(pattern, visible, re.I))
                row = dict(key=key, boundary=add, prompt=prompt, finish=stop, passed=passed, visible=visible)
                with (out/"rows.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row)+"\n")
                rows.append(row)
                print(key, add, passed, stop, flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=20)
    write(out/"result.json", dict(rows=rows, default_changed=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
