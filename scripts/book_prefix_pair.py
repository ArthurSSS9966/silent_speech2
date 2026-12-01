"""Source-text versus paced MONA text on one real, contiguous development scene."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile
import time

from assistant_ab import ROOT, freeze, read, write
from confirmed_text_eval import CFG, OwnedServer
import numpy as np
import psutil

PROTOCOL = ROOT/"configs/book-prefix-pair-v1.json"
GATE = ROOT/"scripts/book_confirm.cjs"
MODES = ("structured", "native-facts")
NATIVE = "Answer the question using only the supplied conversation. If it is unclear, identify the missing information. Give one short answer."


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(raw: np.ndarray, serial: int, engine, w, size: int) -> dict:
    contract = w.InputContract(preprocessing="buffered-extrapolated-v1")
    stream = w.StreamSession(engine,contract,"raw-replay",hop_samples=engine.window)
    stream.committer.phrase = serial
    if raw.ndim != 2 or raw.shape[1] != 8 or not 0 < len(raw) < engine.window or not np.isfinite(raw).all():
        raise ValueError("Unexpected raw recording")
    t = time.perf_counter()
    for seq,pos in enumerate(range(0,len(raw),size)):
        block=raw[pos:pos+size]
        time.sleep(max(0,t+(pos+len(block))/contract.sample_rate-time.perf_counter()))
        if stream.feed(dict(schema=1,seq=seq,start=pos,timestamp=pos/contract.sample_rate,samples=block.tolist())):
            raise ValueError("Unexpected event before final")
    events=stream.finalize_events()
    if len(events)!=1 or events[0]["type"]!="final":
        raise ValueError("Expected exactly one final event")
    return events[0]


def ledger(events: list[dict]) -> list:
    proc=subprocess.run([shutil.which("node"), str(GATE)],input=json.dumps(events),text=True,
                        encoding="utf-8",capture_output=True,check=True,timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
    return json.loads(proc.stdout)


def prefix(ledger_by_id: dict[int,str], end: int, ask: str) -> tuple[list[int],str]:
    ids=[i for i in sorted(ledger_by_id) if i<=end and ledger_by_id[i] is not None]
    if not ids or ids[-1]!=end:
        return [],""
    lines="\n".join(f"{n}. {ledger_by_id[i]}" for n,i in enumerate(ids,1))
    return ids,f"Conversation so far:\n{lines}\n\nTask: {ask}"


def collect(out: Path, spec: dict) -> dict:
    from mona_runtime import assistant_replay_worker as w
    from train_mona_smoke import edit_distance
    w.torch.set_num_threads(2)
    w.torch.set_num_interop_threads(1)
    engine=w.FinalCPU()
    index=read(ROOT/"prepared/paper-diagnostics-20261026-v2/index.json")
    dev={r["id"]:r for r in index["records"] if r["role"]=="dev" and r["split"] in ("calibration","confirmation")}
    data=ROOT.parent/"Dataset/emg_data"
    size=read(ROOT/"configs/browser-e2e-v1.json")["packet_samples"]
    rows, refs, actual=[],[],[]
    for n,i in enumerate(spec["ids"]):
        rel=f"{spec['session']}/{i}_info.json"
        entry=dev[rel]
        info=data/rel
        fp=info.with_name(f"{i}_emg.npy")
        assert digest(fp)==entry["source_emg_sha256"]
        ev=replay(np.load(fp,allow_pickle=False),i,engine,w,size)
        # Reference enters the control only after acoustic decoding, never the model input.
        meta=read(info)
        assert meta["book"]==spec["book"] and meta["sentence_index"]==spec["first_sentence"]+n
        reference=meta["text"]
        refs.append(dict(schema=1,session="reference-control",phrase_id=i,revision=1,type="final",
                         text=reference,speakable=True,abstained=False))
        actual.append(ev)
        def words(s: str) -> list[str]:
            return re.findall(r"[a-z0-9]+", s.casefold().replace("'","").replace("\u2019",""))
        ref,hyp=words(reference),words(ev["text"])
        rows.append(dict(id=i,split=entry["split"],sentence_index=meta["sentence_index"],
                         source_sha256=entry["source_emg_sha256"],metadata_sha256=digest(info),
                         reference=reference,decoded=ev["text"],abstained=ev["abstained"],
                         reference_words=len(ref),word_edits=edit_distance(ref,hyp)))
    write(out/"transcripts.json",rows)
    return {k:dict(zip(spec["ids"],ledger(events),strict=True)) for k,events in (("source",refs),("emg",actual))}


def native(server: OwnedServer, model: str, prompt: str) -> tuple[str,str]:
    r=server.api("chat",dict(model=model,messages=[dict(role="system",content=NATIVE),dict(role="user",content=prompt)],
                             options={**server.opts,"num_predict":320},think=True,stream=False,keep_alive="10m"))
    # Never persist the model's thinking field; truncation is a measured failure, not a retry.
    finish=r.get("done_reason","unknown")
    if not r.get("done") or finish!="stop":
        return "",finish
    answer=r["message"].get("content","").strip()
    if "<think" in answer.lower() or "</think" in answer.lower():
        return "","invalid-display"
    return answer,finish


def main() -> None:
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    assert psutil.virtual_memory().available > 12*1024**3
    spec,cfg=read(PROTOCOL),read(CFG)
    assert spec["ids"]==list(range(296,304))
    out=Path(tempfile.mkdtemp(prefix="book-prefix-",dir=ROOT/"reports"))
    print("Evidence:",out,flush=True)
    def seal() -> dict:
        return dict(frozen=freeze(), protocol=digest(PROTOCOL),script=digest(Path(__file__)),
                    controller=digest(GATE),model=cfg["digest"])
    hashes=seal()
    write(out/"protocol.json",dict(hashes=hashes,scope=spec,modes=MODES,
          native_scope="Secondary diagnostic on all three fact probes: unstructured native chat, thinking enabled, 320-token cap. Changes are a bundle, not a single-factor ablation."))
    lanes=collect(out,spec)
    print("Verified both confirmed ledgers:",len(lanes["emg"]),flush=True)
    with ExitStack() as stack:
        server=OwnedServer(stack,out,"book")
        assert server.models[cfg["model"]]==cfg["digest"]
        server.warm(cfg["model"])
        key,blind={},[]
        for mode in MODES:
            for n,case in enumerate(spec["cases"]):
                if mode=="native-facts" and case["kind"]!="fact":
                    continue
                case_id=mode+"-"+case["id"]
                answers={}
                for lane in (("source","emg") if n%2==0 else ("emg","source")):
                    ids,prompt=prefix(lanes[lane],case["end"],case.get("ask",spec["natural"]))
                    if not ids:
                        answer,reason="","abstained-no-dispatch"
                    elif mode=="native-facts":
                        answer,reason=native(server,cfg["model"],prompt)
                    else:
                        try:
                            answer,reason=server.ask(cfg["model"],spec["instruction"],{"input":prompt}),"stop"
                        except (ValueError,KeyError) as exc:
                            answer,reason="",f"invalid:{type(exc).__name__}"
                    answers[lane]=answer
                    with (out/"trials.jsonl").open("a",encoding="utf-8") as f:
                        f.write(json.dumps(dict(id=case_id,lane=lane,confirmed_ids=ids,prompt=prompt,
                                                answer=answer,finish=reason))+"\n")
                server.check_cpu(cfg["model"])
                order=list(answers)
                random.SystemRandom().shuffle(order)
                key[case_id]=dict(zip("AB",order))
                blind.append(dict(id=case_id,rubric=case["rubric"],**{k:answers[v] for k,v in key[case_id].items()}))
                print("Matched",case_id,flush=True)
    assert hashes==seal()
    write(out/"blind.json",blind)
    write(out/"key.json",key)


if __name__=="__main__":
    main()
