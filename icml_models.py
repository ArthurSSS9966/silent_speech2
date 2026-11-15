"""Single local/VM CLI for versioned, safe MONA training."""

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Optional
import uuid

import typer

REPO = Path(__file__).resolve().parent


def run(
    scratch_dir: Path = typer.Option(REPO / "prepared/runs", "--scratch-dir"),
    librispeech_dir: Optional[Path] = typer.Option(None, "--librispeech-dir"),
    lm_dir: Optional[Path] = typer.Option(None, "--lm-dir"),
    prepared: Path = typer.Option(REPO / "prepared/mona-data-v1", "--prepared"),
    emg_root: Optional[Path] = typer.Option(None, "--emg-root"),
    config: Optional[Path] = typer.Option(None, "--config"),
    debug: bool = typer.Option(True, "--debug/--no-debug"),
    epochs: Optional[int] = typer.Option(None, "--epochs", min=1),
    output: Optional[Path] = typer.Option(None, "--output"),
    resume: Optional[Path] = typer.Option(None, "--resume"),
    loss_mode: str = typer.Option("ctc", "--loss-mode"),
    wandb_offline: bool = typer.Option(False, "--wandb-offline"),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """Train from explicit manifests; preserve archived Slurm experiments unchanged.

    External LibriSpeech/LM roots are recorded for artifact/evaluation lineage.
    The new primary baseline uses EMG and its paired audio, not an implicit
    reuse of executable legacy LibriSpeech cache objects.
    """
    selected = config or REPO / "configs" / ("software-smoke.json" if debug else "causal-primary.json")
    value = json.loads(selected.read_text(encoding="utf-8"))
    value["asset_roots"] = {"librispeech": str(librispeech_dir.resolve()) if librispeech_dir else None,
                            "lm": str(lm_dir.resolve()) if lm_dir else None}
    for path in (librispeech_dir, lm_dir, emg_root):
        if path is not None and not path.is_dir():
            raise typer.BadParameter(f"Declared asset directory is missing: {path}")
    scratch_dir.mkdir(parents=True, exist_ok=True)
    resolved_dir = scratch_dir / "resolved-configs"
    resolved_dir.mkdir(exist_ok=True)
    resolved = resolved_dir / f"{uuid.uuid4().hex}.json"
    resolved.write_text(json.dumps(value, indent=2), encoding="utf-8")
    destination = output or scratch_dir / ("debug-" + uuid.uuid4().hex[:8] if debug else "causal-primary-v1")
    environment = os.environ.copy()
    if emg_root:
        environment["MONA_EMG_ROOT"] = str(emg_root.resolve())
    command = [sys.executable, "-m", "mona_runtime.training", "--config", str(resolved),
               "--prepared", str(prepared.resolve()), "--output", str(destination.resolve()), "--loss-mode", loss_mode]
    if epochs is not None:
        command += ["--epochs", str(epochs)]
    if resume:
        command += ["--resume", str(resume.resolve())]
    if wandb_offline:
        command += ["--wandb-offline"]
    if dry_run:
        command += ["--dry-run"]
    raise typer.Exit(subprocess.call(command, cwd=REPO, env=environment))


if __name__ == "__main__":
    typer.run(run)
