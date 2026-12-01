"""Create hash-bound local bundles without copying data or large language models."""

import argparse
import json
from pathlib import Path
import shutil

import torch

from mona_runtime.assets import sha256
from mona_runtime.frontend import BufferedFrontendConfig


def create_bundle(checkpoint: Path, output: Path, lexicon: Path, lm: Path,
                  preprocessing: str, window_samples: int, module_dir: Path | None = None,
                  input_preprocessing: str | None = None) -> Path:
    if output.exists():
        raise ValueError("Use a new release directory; preserve rollback bundles")
    model = torch.load(checkpoint, map_location="cpu", weights_only=True)
    report_path = checkpoint.parent / "report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        if "target_checks" in report:
            expected = max(row["input_frames"] for row in report["target_checks"]) * 8
            if window_samples != expected or sha256(checkpoint) != report.get("checkpoint_sha256"):
                raise ValueError("Diagnostic release must retain its exact trained evaluation window and checkpoint")
    if "window_samples" in model and window_samples != model["window_samples"]:
        raise ValueError("Exported model input window differs from release")
    if not {"state_dict", "config", "tokens"} <= model.keys():
        raise ValueError("Export a standalone MONA checkpoint first")
    saved_preprocessing = model.get("preprocessing", "prepared-v1")
    if preprocessing != saved_preprocessing:
        raise ValueError("Do not re-label an offline checkpoint as causally trained")
    incoming = input_preprocessing or preprocessing
    if incoming != preprocessing and not (incoming == "buffered-offline-v1" and preprocessing == "prepared-v1"):
        raise ValueError("Unsupported raw-input adapter for the trained checkpoint")
    if type(window_samples) is not int or not 64 <= window_samples <= 16384 or window_samples % 8:
        raise ValueError("Window must be a bounded multiple of eight")
    output.mkdir(parents=True)
    shutil.copy2(checkpoint, output / "model.pt")
    assets = {}
    for key, asset in (("checkpoint", output / "model.pt"), ("lexicon", lexicon), ("language_model", lm)):
        assets[key] = {"path": "model.pt" if key == "checkpoint" else str(asset.resolve()),
                       "sha256": sha256(asset), "bytes": asset.stat().st_size}
    bundle = {"schema": 1, "qualification": "software-diagnostic-not-independent-WER",
              "live_qualified": False, "preprocessing": preprocessing, "tokens": model["tokens"],
              "window_samples": window_samples, "beam_size": 50, "minimum_confidence": 0.0,
              "assets": assets, "kenlm_module_dir": str(module_dir.resolve()) if module_dir else None,
              "asset_distribution": "Local mounts only; verify upstream model/dictionary permissions before redistribution",
              "tts": {"windows": "SAPI installed voice, no redistribution", "linux": "espeak-ng GPL-3.0-or-later"}}
    if incoming == "buffered-offline-v1":
        bundle.update(input_preprocessing=incoming, frontend=BufferedFrontendConfig().to_dict(),
                      frontend_source_sha256=sha256(Path(__file__).with_name("frontend.py")),
                      qualification="delayed-offline-adapter-diagnostic-not-live-qualified")
    path = output / "bundle.json"
    path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    linux = json.loads(json.dumps(bundle))
    linux["kenlm_module_dir"] = None
    linux["assets"]["lexicon"]["path"] = "/assets/cmudict.txt"
    linux["assets"]["language_model"]["path"] = "/assets/lm.binary"
    (output / "bundle-linux.json").write_text(json.dumps(linux, indent=2), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lexicon", type=Path, default=Path("cmudict.txt"))
    parser.add_argument("--lm", type=Path, default=Path("lm.binary"))
    parser.add_argument("--kenlm-module-dir", type=Path)
    parser.add_argument("--preprocessing", choices=["prepared-v1", "causal-v1"], required=True)
    parser.add_argument("--input-preprocessing", choices=["prepared-v1", "causal-v1", "buffered-offline-v1"])
    parser.add_argument("--window-samples", type=int, required=True)
    args = parser.parse_args()
    print(create_bundle(args.checkpoint, args.output, args.lexicon, args.lm,
                        args.preprocessing, args.window_samples, args.kenlm_module_dir, args.input_preprocessing))


if __name__ == "__main__":
    main()
