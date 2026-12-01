"""Bounded owned-process launcher for an isolated local browser replay service."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_bounded_latency import now, run_child, save, workspace_path


async def serve(root: Path, port: int) -> None:
    import uvicorn
    from mona_runtime.continuous_service import create_continuous_app
    app = create_continuous_app(root)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port,
        log_level="warning", ws_max_queue=16, timeout_graceful_shutdown=40))

    async def monitor() -> None:
        while not server.started:
            await asyncio.sleep(.2)
        if app.state.failure:
            server.should_exit = True
            return
        print(json.dumps({"stage":"warmup", "pid":os.getpid(), "utc":now(),
            "health":app.state.engine.health(), "tts":app.state.tts.engine,
            "tts_pid":app.state.tts.worker.process.pid,
            "tts_startup_seconds":app.state.tts.startup_seconds}), flush=True)
        deadline = time.monotonic()+2400
        while not (root/"run.json").exists() and time.monotonic()<deadline:
            await asyncio.sleep(1)
        server.should_exit = True

    monitor_task = asyncio.create_task(monitor())
    try:
        await server.serve()
    finally:
        monitor_task.cancel()
        await asyncio.gather(monitor_task, return_exceptions=True)
    print(json.dumps({"stage":"service_stopped", "utc":now(),
        "worker_exited":getattr(app.state, "tts", None) is None or
        app.state.tts.worker.process.poll() is not None}), flush=True)
    if app.state.failure:
        raise RuntimeError(app.state.failure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--serve", action="store_true")
    args = parser.parse_args()
    root = workspace_path(args.root)
    if args.serve:
        asyncio.run(serve(root, args.port))
        return
    receipt_path = root/"launch.json"
    if receipt_path.exists() or (root/"run.json").exists():
        raise ValueError("Preserve existing launches; no automatic retry")
    # Read-only preflight; never reset the GPU or terminate unrelated processes.
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.free,utilization.gpu",
                                   "--format=csv,noheader,nounits"], text=True, timeout=10).strip()
    fields = gpu.split(",")
    if len(fields)!=3 or "RTX 4090" not in fields[0] or int(fields[1])<18000 or int(fields[2])>10:
        raise RuntimeError(f"GPU not idle/available; no launch: {gpu}")
    receipt = {"receipt_path":str(receipt_path), "parent_pid":os.getpid(), "utc_start":now(),
               "gpu_preflight":gpu, "status":"starting", "training_launched":False}
    with receipt_path.open("x", encoding="utf-8") as file:
        json.dump(receipt,file,indent=2)
    python = str(ROOT/".conda/mona_train/python.exe")
    os.environ.update(MONA_DEVICE="cuda", MONA_THREADS="2", OMP_NUM_THREADS="2",
                      MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    try:
        code = run_child([python,"-u","scripts/cuda_readiness_probe.py","torch"],
                         root/"probe",receipt,"probe",30)
        if code:
            raise RuntimeError("Owned CUDA probe failed")
        code = run_child([python,"-u",str(Path(__file__).resolve()),"--serve","--root",str(root),
                          "--port",str(args.port)],root/"server",receipt,"server",2700,240)
        if code:
            raise RuntimeError(f"Isolated service failed: {code}")
        receipt["status"] = "stopped" if (root/"run.json").exists() else "no-browser-result"
    except Exception as error:
        receipt.update(status="failed",error=str(error))
        raise
    finally:
        receipt["utc_end"] = now()
        save(receipt_path,receipt)


if __name__ == "__main__":
    main()
