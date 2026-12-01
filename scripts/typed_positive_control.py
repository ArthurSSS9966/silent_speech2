"""CPU-only diagnosis of local typed chat, independent of MONA and all signal data."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from contextlib import ExitStack

import psutil
from assistant_ab import ROOT, read, write
from confirmed_text_eval import CFG, OwnedServer

STAGES = ("bare", "system", "system+schema", "system+schema+history", "fact-in-history")
VALUES = ("midnight", "noon")
QUESTION = "When will I return the book?"
SCHEMA = {"type":"object", "properties":{"reply":{"type":"string"}}, "required":["reply"],
          "additionalProperties":False}
PROMPT_PATH = ROOT/"configs/book-prefix-pair-v1.json"


def request_body(stage: str, value: str, model: str, options: dict, instruction: str) -> dict:
    if stage not in STAGES or value not in VALUES:
        raise ValueError("Unregistered condition")
    fact = f"I will return the book by {value}."
    history = [{"role":"user","content":"My notebook is green."},{"role":"assistant","content":"Understood."}]
    messages = [] if stage=="bare" else [{"role":"system","content":instruction}]
    if stage=="fact-in-history":
        history += [{"role":"user","content":fact},{"role":"assistant","content":"Understood."}]
    if stage in STAGES[3:]:
        messages += history
    messages.append({"role":"user","content":QUESTION if stage=="fact-in-history" else f"{fact} {QUESTION}"})
    body=dict(model=model, messages=messages, stream=False, keep_alive="10m", think=False, options=options)
    if stage in STAGES[2:]:
        body["format"]=SCHEMA
    return body


def assess(r: dict, expected: str, strict_json: bool) -> dict:
    msg=r.get("message",{})
    content=msg.get("content","").strip()
    reason=r.get("done_reason")
    reason=reason if isinstance(reason,str) else "unspecified"
    parsed=None
    try:
        obj=json.loads(content)
        if isinstance(obj,dict) and set(obj)=={"reply"} and isinstance(obj["reply"],str):
            parsed=obj["reply"].strip()
    except (ValueError, TypeError):
        pass
    surface=parsed if parsed is not None else content
    meta=bool(re.search(r"</?think\b|\b(?:the user|system prompt|my reasoning|the prompt|I need to|user asks|I should answer)\b",
                        surface,re.I))
    display=surface if surface and not meta and len(surface)<=300 and not any(c in surface for c in "<>{}") else ""
    # Allow natural paraphrases; reject a hedged choice, negation or echoed question.
    keys={"midnight":r"\b(?:midnight|12\s*(?::00\s*)?a\.?m\.?)\b",
          "noon":r"\b(?:noon|midday|12\s*(?::00\s*)?p\.?m\.?)\b"}
    opposite=next(x for x in VALUES if x!=expected)
    semantic=bool(display and re.search(keys[expected],display,re.I) and not re.search(keys[opposite],display,re.I)
                  and not re.search(r"\?|\b(?:not|never|uncertain|unknown|unsure|maybe|possibly)\b",display,re.I))
    full=bool(r.get("done") and reason=="stop")
    parse_ok=not strict_json or parsed is not None
    return dict(pass_final=full and parse_ok and semantic,contains_correct_final=semantic,
                parse_ok=parse_ok,json_reply=parsed is not None,finish=reason,done=bool(r.get("done")),
                content_chars=len(content),thinking_chars=len(msg.get("thinking","")),meta_filtered=meta,
                visible=display,content_sha256=hashlib.sha256(content.encode()).hexdigest(),
                eval_tokens=r.get("eval_count"),prompt_tokens=r.get("prompt_eval_count"))


def disk_identity(model: str, expected: str) -> dict:
    root=Path(os.environ["OLLAMA_MODELS"])
    name,tag=model.split(":")
    mf=root/"manifests/registry.ollama.ai/library"/name/tag
    if hashlib.sha256(mf.read_bytes()).hexdigest()!=expected:
        raise ValueError("Local manifest digest differs from the frozen model")
    manifest=read(mf)
    results=[]
    for layer in [manifest["config"],*manifest["layers"]]:
        alg,hexsum=layer["digest"].split(":")
        assert alg=="sha256"
        blob=root/"blobs"/f"sha256-{hexsum}"
        h=hashlib.sha256()
        with blob.open("rb") as f:
            for chunk in iter(lambda:f.read(4<<20),b""):
                h.update(chunk)
        if h.hexdigest()!=hexsum or blob.stat().st_size!=layer["size"]:
            raise ValueError("Local blob does not match its declared hash and length")
        results.append({"kind":layer["mediaType"],"sha256":hexsum,"bytes":layer["size"]})
    return {"manifest_sha256":expected,"verified_blobs":results}


def run() -> None:
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    if psutil.virtual_memory().available<12*1024**3:
        raise RuntimeError("Insufficient free system memory")
    cfg=read(CFG)
    model,expected=cfg["model"],cfg["digest"]
    instruction=read(PROMPT_PATH)["instruction"]
    out=Path(tempfile.mkdtemp(prefix="typed-control-",dir=ROOT/"reports"))
    print("Evidence:",out,flush=True)
    write(out/"protocol.json",dict(stages=STAGES,values=VALUES,model=model,expected=expected,instruction=instruction,
          source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          endpoints="POST /api/chat only; structured and unstructured modes",cpu_only=True,
          plan="Test both counterfactuals per stage, then repeat bare and the first failing non-bare stage. If bare fails, test prompt batch size 1 and increased output budget separately on bare. Debug controls are not production promotion. Never store model thinking."))
    write(out/"assets.json",disk_identity(model,expected))
    rows=[]
    with ExitStack() as stack:
        server=OwnedServer(stack,out,"positive")
        if server.models.get(model)!=expected:
            raise ValueError("Served tag identity changed")
        show=server.api("show",{"model":model})
        write(out/"runtime.json",dict(version=server.api("version"),details=show.get("details"),
              capabilities=show.get("capabilities"),template_sha256=hashlib.sha256(show.get("template","").encode()).hexdigest(),
              parameters=show.get("parameters"),options=server.opts))
        server.warm(model)

        def trial(stage: str, value: str, label: str, change: dict | None=None) -> dict:
            body=request_body(stage,value,model,{**server.opts,**(change or {})},instruction)
            started=time.perf_counter()
            response=server.api("chat",body)
            row=dict(stage=stage,condition=label,value=value,elapsed_s=time.perf_counter()-started,
                     request=body,**assess(response,value,"format" in body))
            server.check_cpu(model)
            with (out/"rows.jsonl").open("a",encoding="utf-8") as log:
                log.write(json.dumps(row)+"\n")
            rows.append(row)
            print(label,stage,value,row["pass_final"],row["finish"],flush=True)
            return row

        for n,stage in enumerate(STAGES):
            for value in VALUES[::1 if n%2==0 else -1]:
                trial(stage,value,"matrix")
        first=next((s for s in STAGES if not all(r["pass_final"] for r in rows if r["stage"]==s)),None)
        failing_layer=next((s for s in STAGES[1:] if not all(r["pass_final"] for r in rows if r["stage"]==s)),None)
        for stage in ["bare"]+([failing_layer] if failing_layer else []):
            for value in reversed(VALUES):
                trial(stage,value,"repeat")
        if first=="bare":
            for label,change in [("batch-one",{"num_batch":1}),("larger-budget",{"num_predict":384})]:
                for value in VALUES:
                    trial("bare",value,label,change)
    write(out/"result.json",dict(first_failing_stage=first,
        counts={label:{s:[sum(x["pass_final"] for x in rows if (x["condition"],x["stage"])==(label,s)),
                          sum(1 for x in rows if (x["condition"],x["stage"])==(label,s))]
                       for s in STAGES if any((x["condition"],x["stage"])==(label,s) for x in rows)}
                for label in dict.fromkeys(r["condition"] for r in rows)},
        requests=len(rows),same_model=True,no_default_change=True))


if __name__=="__main__":
    run()
