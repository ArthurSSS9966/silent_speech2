"""Read-only same-GGUF positive control using two sequential loopback CPU runtimes."""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib import request
import zipfile

from assistant_ab import ROOT, NoRedirect, read, write
from confirmed_text_eval import OwnedServer
from typed_positive_control import QUESTION, VALUES, SCHEMA, assess, request_body
import psutil

ARCHIVE = "2f3dcb3aea4f52bf734f52040d2a688bdd76c2f762ae200a159646b37d84e393"
BIN = ROOT/".cache/typed-diag-llamacpp-b12559"
SENTINEL = "\uff5c"


def checksum(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(4<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def raw_prompt(value: str) -> str:
    # Identical literal UTF-8 prompt at both raw-completion endpoints.
    return f"<{SENTINEL}User{SENTINEL}>I will return the book by {value}. {QUESTION}<{SENTINEL}Assistant{SENTINEL}><think>\n\n</think>\n\n"


def run(parent: Path) -> None:
    assert (parent/"result.json").is_file(), "Never overlap with the primary runner"
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    assert psutil.virtual_memory().available>12*1024**3
    out=parent/"same-weights"
    out.mkdir(exist_ok=False)
    p,assets=read(parent/"protocol.json"),read(parent/"assets.json")
    model=p["model"]
    layer,=[r for r in assets["verified_blobs"] if r["kind"].endswith(".model")]
    path=Path(os.environ["OLLAMA_MODELS"])/"blobs"/("sha256-"+layer["sha256"])
    assert checksum(path)==layer["sha256"] and checksum(BIN/"official-cpu.zip")==ARCHIVE
    exe=BIN/"bin/llama-server.exe"
    with zipfile.ZipFile(BIN/"official-cpu.zip") as z:
        for name in z.namelist():
            if name.lower().endswith((".exe",".dll")):
                assert checksum(BIN/"bin"/name)==hashlib.sha256(z.read(name)).hexdigest()
    write(out/"protocol.json",dict(weights=layer["sha256"],archive=ARCHIVE,code=checksum(Path(__file__)),
               plan="Two identical literal prompts, greedy raw completion on each runtime. Then test portable native chat across bare/system/schema/history. Two unseen typed controls. Never switch the product.",cpu_threads=2))
    rows=[]
    def record(name: str, value: str, body: dict, resp: dict, structured: bool=False) -> None:
        grade=assess(resp,value,structured)
        row=dict(runtime=name,input=value,request=body,**grade)
        rows.append(row)
        with (out/"rows.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps(row)+"\n")
        print(name,value,row["pass_final"],row["finish"],flush=True)
    with ExitStack() as stack:
        old=OwnedServer(stack,out,"raw")
        assert old.models.get(model)==p["expected"]
        old.warm(model)
        for value in VALUES:
            body=dict(model=model,prompt=raw_prompt(value),raw=True,stream=False,
                      options={**old.opts,"temperature":0,"repeat_penalty":1.1,"repeat_last_n":64})
            r=old.api("generate",body)
            record("ollama-raw",value,body,{**r,"message":{"content":r.get("response",""),"thinking":r.get("thinking","")}})
            old.check_cpu(model)
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    http=request.build_opener(request.ProxyHandler({}),NoRedirect())
    def api(route: str, obj: dict | None=None) -> dict:
        data=json.dumps(obj).encode() if obj is not None else None
        with http.open(request.Request(f"http://127.0.0.1:{port}/{route}",data=data,
                                       headers={"Content-Type":"application/json"}),timeout=280) as sr:
            return json.load(sr)
    args=[str(exe),"-m",str(path),"--alias","local-gguf","--offline","--host","127.0.0.1","--port",str(port),
          "-ngl","0","-c","2048","-t","2","-tb","2","-np","1","--reasoning","off"]
    with (out/"llama-server.log").open("xb") as log:
        proc=subprocess.Popen(args,stdout=log,stderr=log,cwd=exe.parent,
                              creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError("Portable server exited; see dedicated log")
                try:
                    if api("health").get("status")=="ok":
                        break
                except OSError:
                    pass
                time.sleep(.5)
            else:
                raise TimeoutError("Portable model not ready")
            props=api("props")
            template=props.get("chat_template","")
            write(out/"portable-runtime.json",dict(build=props.get("build_info"),args=args,
                  template_sha256=hashlib.sha256(str(template).encode()).hexdigest(),
                  template_present=bool(template)))
            for value in VALUES:
                body=dict(prompt=raw_prompt(value),temperature=0,n_predict=128,seed=42,stream=False,
                          repeat_penalty=1.1,repeat_last_n=64,cache_prompt=False)
                r=api("completion",body)
                stop=r.get("stop_type")
                record("llamacpp-raw",value,body,dict(done=r.get("stop",stop in ("eos","word","limit")),done_reason="length" if stop=="limit" else "stop" if stop in ("eos","word") else str(stop),
                       message={"content":r.get("content","")},eval_count=r.get("tokens_predicted"),prompt_eval_count=r.get("tokens_evaluated")))
            for stage in p["stages"]:
                for value in VALUES:
                    m=request_body(stage,value,model,{},p["instruction"])
                    body=dict(model="local-gguf",messages=m["messages"],stream=False,temperature=.25,seed=42,
                              max_tokens=128,top_p=.95,top_k=40,repeat_penalty=1.1)
                    if "format" in m:
                        body["response_format"]={"type":"json_schema","json_schema":{"name":"reply","schema":SCHEMA}}
                    c=api("v1/chat/completions",body)["choices"][0]
                    record("llamacpp-chat-"+stage,value,body,dict(done=True,done_reason=c["finish_reason"],message=c["message"]),
                           "format" in m)
            held=[]
            for prompt,expected in [("The lampshade is teal. What color is the lampshade?","teal"),
                                    ("I left my lunch in locker seven. In which locker is my lunch?","seven")]:
                c=api("v1/chat/completions",dict(model="local-gguf",messages=[dict(role="user",content=prompt)],
                      temperature=.25,seed=42,max_tokens=128))["choices"][0]
                text=c["message"]["content"].strip()
                safe=len(text)<=250 and "<" not in text and ">" not in text and "?" not in text
                passed=c["finish_reason"]=="stop" and safe and (expected in text.lower().split() or
                    expected in text.lower().strip(".! ").split() or (expected=="seven" and "7" in text))
                held.append(dict(prompt=prompt,expected=expected,visible=text if safe else "",passed=bool(passed)))
            write(out/"generalization.json",held)
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=20)
    write(out/"result.json",dict(counts={k:[sum(r["pass_final"] for r in rows if r["runtime"]==k),
                  sum(1 for r in rows if r["runtime"]==k)] for k in dict.fromkeys(r["runtime"] for r in rows)},
                  held_out_passed=sum(h["passed"] for h in held),working_model_unchanged=True))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
