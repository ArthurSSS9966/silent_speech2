"""Small staged CUDA probes; run externally with a strict process deadline."""

import argparse
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time


def emit(stage: str, **values: object) -> None:
    print(json.dumps(dict(stage=stage, pid=os.getpid(), utc=datetime.now(timezone.utc).isoformat(),
                          **values)), flush=True)


def driver_probe() -> None:
    path = Path(os.environ["SystemRoot"]) / "System32" / "nvcuda.dll"
    emit("driver_load", path=str(path))
    driver = ctypes.WinDLL(str(path))
    version, count = ctypes.c_int(), ctypes.c_int()
    for name, args in (("cuDriverGetVersion", (ctypes.byref(version),)), ("cuInit", (0,)),
                       ("cuDeviceGetCount", (ctypes.byref(count),))):
        emit("driver_call", function=name)
        started = time.perf_counter()
        result = getattr(driver, name)(*args)
        emit("driver_return", function=name, code=result, seconds=time.perf_counter() - started)
        if result:
            raise RuntimeError(f"{name} failed with CUDA driver code {result}")
    emit("driver_ready", driver_version=version.value, devices=count.value)


def torch_probe() -> None:
    emit("torch_import")
    import torch
    torch.set_num_threads(1)
    emit("torch_imported", torch_version=torch.__version__, cuda_version=torch.version.cuda)
    emit("cuda_operation")
    started = time.perf_counter()
    x = torch.ones((8, 8), device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        y = x @ x
    torch.cuda.synchronize()
    if not torch.equal(y.float().cpu(), torch.full((8, 8), 8.0)):
        raise ValueError("CUDA result incorrect")
    emit("cuda_ready", device=torch.cuda.get_device_name(), bf16=torch.cuda.is_bf16_supported(),
         seconds=time.perf_counter() - started)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("driver", "torch"))
    args = parser.parse_args()
    emit("probe_start", mode=args.mode)
    (driver_probe if args.mode == "driver" else torch_probe)()
    emit("probe_complete")


if __name__ == "__main__":
    main()
