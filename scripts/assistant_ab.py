"""Opt-in matched CPU assistant benchmark. Does not modify a deployment or train."""
import argparse
import ctypes
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib import request

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/assistant-ab-en-v1.json"
FIX = ROOT / "prepared/browser-e2e-20261026-v2"
BUNDLE = ROOT / "prepared/latency-paced-20261026-v1/release/bundle.json"
CLOCK = time.perf_counter
os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                  OPENBLAS_NUM_THREADS="2", OLLAMA_NO_CLOUD="1")
sys.path.insert(0, str(ROOT))


def write(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as dst:
        json.dump(value, dst, ensure_ascii=True, indent=2)


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def freeze() -> dict:
    paths = [CONFIG, BUNDLE, FIX / "manifest.json", *(FIX / "fixtures" / f"{i:02}.json" for i in (0, 1)),
             ROOT / "mona_runtime/assistant_replay_worker.py", ROOT / "mona_runtime/web/assistant/loop.js",
             ROOT / "scripts/assistant_ab_click.cjs", Path(__file__)]
    sums = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if sums[str(BUNDLE.relative_to(ROOT))] != "c970e585c92277a86f91ad5a3210d9d2e1304da81140d8c0aec33ca406269397":
        raise RuntimeError("Not the frozen replay bundle")
    return sums


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise RuntimeError("No redirects from the private model endpoint")


class Server:
    def __init__(self, stack: ExitStack, out: Path, stage: str) -> None:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.addr = "127.0.0.1:" + str(sock.getsockname()[1])
        log = stack.enter_context((out / f"ollama-{stage}.log").open("xb"))
        self.http = request.build_opener(request.ProxyHandler({}), NoRedirect())
        self.proc = subprocess.Popen([shutil.which("ollama"), "serve"], stdout=log, stderr=log,
            creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
            env={**os.environ, "OLLAMA_HOST": self.addr, "GGML_VK_VISIBLE_DEVICES": "-1",
                 "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_MAX_LOADED_MODELS": "1"})
        self.loaded = None
        stack.callback(self.close)
        for _ in range(120):
            if self.proc.poll() is not None:
                raise RuntimeError("Private server exited")
            try:
                self.models = {m["name"]: m["digest"] for m in self.api("tags")["models"]}
                break
            except OSError:
                time.sleep(.15)
        else:
            raise RuntimeError("Private server not responding")
        self.opts = dict(num_gpu=0, num_thread=2, num_ctx=2048, num_predict=128, temperature=.25, seed=42)

    def api(self, route: str, body: dict | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = request.Request("http://" + self.addr + "/api/" + route, data=data,
                              headers={"Content-Type": "application/json"})
        with self.http.open(req, timeout=180) as r:
            return json.load(r)

    def check_cpu(self, model: str) -> None:
        ps = self.api("ps")["models"]
        if len(ps) != 1 or ps[0]["name"] != model or ps[0].get("size_vram") != 0:
            raise RuntimeError("Exclusive CPU residency not verified")

    def warm(self, model: str) -> None:
        if self.loaded == model:
            self.check_cpu(model)
            return
        if model not in self.models:
            raise RuntimeError("Weights not installed; no implicit download")
        self.unload()
        self.loaded = model
        self.api("generate", dict(model=model, prompt="", stream=False, keep_alive="10m", options=self.opts))
        self.check_cpu(model)

    def unload(self) -> None:
        if self.loaded:
            self.api("generate", dict(model=self.loaded, stream=False, keep_alive=0))
            self.loaded = None

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                self.unload()
        finally:
            if self.proc.poll() is None:
                self.proc.terminate()
            self.proc.wait(timeout=15)

    def ask(self, model: str, system: str, case: dict) -> str:
        msgs = [dict(role="system", content=system)]
        for q, a in case.get("history", []):
            msgs.extend([dict(role="user", content=q), dict(role="assistant", content=a)])
        msgs.append(dict(role="user", content=case["input"]))
        schema = {"type": "object", "properties": {"reply": {"type": "string"}},
                  "required": ["reply"], "additionalProperties": False}
        extra = {"think": False} if model.startswith("deepseek-r1") else {}
        r = self.api("chat", dict(model=model, messages=msgs, format=schema, options=self.opts,
                                  stream=False, keep_alive="10m", **extra))
        if not r.get("done") or r.get("done_reason") != "stop":
            raise ValueError("Incomplete reply: " + str(r.get("done_reason")))
        reply = json.loads(r["message"]["content"])["reply"].strip()
        if not 0 < len(reply) <= 600 or any(c in reply for c in "<>"):
            raise ValueError("Invalid spoken reply")
        return reply


def quality(server: Server, out: Path, cfg: dict) -> None:
    outputs = {}
    for model in cfg["models"]:
        server.warm(model)
        for case in cfg["cases"]:
            try:
                result = {"reply": server.ask(model, cfg["system"], case)}
            except (ValueError, KeyError) as exc:
                result = {"error": str(exc)}
            outputs[(model, case["id"])] = result
            with (out / "responses.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps({"id": case["id"], "model": model, **result}) + "\n")
        server.check_cpu(model)
    blind, key = [], {}
    for case in cfg["cases"]:
        models = cfg["models"][:]
        random.SystemRandom().shuffle(models)
        key[case["id"]] = dict(zip("AB", models))
        blind.append({**case, **{k: outputs[(v, case["id"])] for k, v in key[case["id"]].items()}})
    write(out / "blinded.json", blind)
    write(out / "key.json", key)


def trial(engine, audio, tts, worker, server: Server, model: str, cfg: dict, i: int, seq: int) -> dict:
    raw = worker.replay(engine, read(FIX / "manifest.json"), i, seq)
    with subprocess.Popen([shutil.which("node"), str(ROOT / "scripts/assistant_ab_click.cjs")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
            creationflags=subprocess.CREATE_NO_WINDOW) as click:
        def exchange(msg: dict) -> dict:
            click.stdin.write(json.dumps(msg) + "\n")
            click.stdin.flush()
            return json.loads(click.stdout.readline())
        try:
            if not exchange({"event": raw["event"]}).get("review"):
                raise RuntimeError("No reviewable final")
            before = CLOCK()
            q = exchange({"confirm": True})["question"]
            after = CLOCK()
            if q != raw["event"]["text"]:
                raise RuntimeError("Confirmed text mismatch")
            answer = server.ask(model, cfg["system"], {"input": q})
            ready = CLOCK()
            if exchange({"answer": answer}).get("say") != answer:
                raise RuntimeError("Playback gate failed")
        finally:
            click.stdin.close()
    wav = tts.synthesize(answer)
    played = audio.play(Path(wav["path"]))
    if not audio.end.wait(45):
        raise RuntimeError("Audio did not drain")
    audio.stream.stop()
    if audio.stream.active or played["dac"] < ready:
        raise RuntimeError("Invalid audio clock or stream")
    server.check_cpu(model)
    return dict(model=model, fixture=i, recording=raw["recording"], sha256=raw["fixture_sha256"],
                text=q, answer=answer, device=played["device"], decoded_after_endpoint_s=raw["final"]-raw["endpoint"],
                confirm_to_answer_s=ready-before, tts_s=wav["synthesis_seconds"], drained=True,
                confirm_to_dac_upper_s=played["dac"]-before, confirm_to_dac_lower_s=played["dac"]-after)


def run() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("quality", "replay"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    cfg = read(CONFIG)
    if args.stage == "quality":
        out = Path(tempfile.mkdtemp(prefix="assistant-ab-", dir=ROOT / "reports"))
        write(out / "freeze.json", freeze())
    else:
        out = args.out.resolve()
        if freeze() != read(out / "freeze.json") or not (out / "blinded.json").is_file():
            raise RuntimeError("Missing matched quality stage or frozen identity mismatch")
    print("Run directory:", out, flush=True)
    with ExitStack() as stack:
        server = Server(stack, out, args.stage)
        identities = {m: server.models[m] for m in cfg["models"]}
        if args.stage == "quality":
            write(out / "models.json", identities)
            quality(server, out, cfg)
        else:
            if identities != read(out / "models.json"):
                raise RuntimeError("Model identity changed")
            from mona_runtime import assistant_replay_worker as worker
            worker.torch.set_num_threads(2)
            worker.torch.set_num_interop_threads(1)
            audio = worker.Headphones()
            stack.callback(audio.stop)
            engine = worker.FinalCPU()
            tts = worker.PersistentSapiTTS(out / "audio")
            stack.callback(tts.close)
            seq = 0
            texts = {}
            for m, order in [(0, (0, 1)), (1, (0, 1)), (1, (1, 0)), (0, (1, 0))]:
                model = cfg["models"][m]
                server.warm(model)
                for i in order:
                    row = trial(engine, audio, tts, worker, server, model, cfg, i, seq)
                    if texts.setdefault(i, row["text"]) != row["text"]:
                        raise RuntimeError("Unmatched decoded input")
                    write(out / f"replay-{seq}.json", row)
                    seq += 1
    if freeze() != read(out / "freeze.json"):
        raise RuntimeError("Frozen identity changed")
    write(out / f"{args.stage}-complete.json", {"completed": True, "acoustic_onset_measured": False})
    print("Finished:", args.stage, flush=True)


if __name__ == "__main__":
    run()
