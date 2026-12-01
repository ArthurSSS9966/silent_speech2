"""Hash-bound, opt-in runtime policy for a development-validated latency candidate."""

import json
from pathlib import Path
from typing import Any

from flashlight.lib.text.dictionary import create_word_dict, load_words
from torchaudio.models.decoder import ctc_decoder

from mona_runtime.assets import sha256
from mona_runtime.low_latency import MemoizedKenLM, ShortBufferConfig


POLICY = {"precision": "bf16", "padding": "stride-floor-unpadded", "decoder": "native-kenlm",
          "partial_beam_size": 10}


def selected_config(selected: dict) -> ShortBufferConfig:
    if selected.get("frontend_kind") == "buffered-extrapolated-v1":
        from mona_runtime.predictive_frontend import PredictiveConfig
        return PredictiveConfig(**selected["frontend"])
    return ShortBufferConfig(**selected["frontend"])


def make_native_pair(lexicon: Path, model: Path, tokens: list[str], module: Path | None,
                     beam: int) -> tuple[Any, Any, Any]:
    from mona_runtime.native_lm import native_decoder
    final, lm, pinned = native_decoder(lexicon, model, tokens, module, beam)
    partial = ctc_decoder(lexicon=str(lexicon), tokens=tokens, lm=lm, blank_token="_", sil_token="|",
                          nbest=1, lm_weight=2, word_score=0, beam_size=POLICY["partial_beam_size"])
    return final, partial, (lm, pinned)


def make_cached_decoder(lexicon: Path, model: Path, tokens: list[str], module: Path | None,
                        beam: int) -> tuple[Any, MemoizedKenLM]:
    words = create_word_dict(load_words(str(lexicon)))
    lm = MemoizedKenLM(model, words, module, "lower")
    decoder = ctc_decoder(lexicon=str(lexicon), tokens=tokens, lm=lm, blank_token="_", sil_token="|",
                          nbest=1, lm_weight=2, word_score=0, beam_size=beam)
    if (decoder.word_dict.index_size() != words.index_size() or any(
            decoder.word_dict.get_entry(i) != words.get_entry(i) for i in range(words.index_size()))):
        raise ValueError("Cached decoder vocabulary differs from KenLM")
    return decoder, lm


def verify_policy(bundle: dict) -> None:
    if bundle.get("inference_policy") != POLICY or bundle.get("live_qualified"):
        raise ValueError("Unsupported or falsely live-qualified experimental inference policy")
    for name, digest in bundle["latency_source_sha256"].items():
        path = Path(__file__).parent / name
        if path.name != name or sha256(path) != digest:
            raise ValueError(f"Latency implementation changed after packaging: {name}")
    evidence = bundle["latency_evidence"]
    reports = {}
    for key in ("selection", "confirmation"):
        path = Path(evidence[key]["path"])
        if sha256(path) != evidence[key]["sha256"]:
            raise ValueError("Validated accuracy evidence changed")
        reports[key] = json.loads(path.read_text())
    selection, confirmation = reports["selection"], reports["confirmation"]
    if (not selection["complete"] or not confirmation["complete"]
            or not selection["passed"] or not confirmation["passed"]
            or not selection["gates"] or not confirmation["gates"]
            or not all(selection["gates"].values()) or not all(confirmation["gates"].values())
            or selection["selected"] != confirmation["selected"]
            or selection["protected_artifacts"] != confirmation["protected_artifacts"]
            or confirmation["selection_sha256"] != evidence["selection"]["sha256"]
            or selection["protocol_sha256"] != confirmation["protocol_sha256"]
            or selection["checkpoint_sha256"] != confirmation["checkpoint_sha256"]
            or bundle["beam_size"] != selection["selected"]["beam"]
            or bundle["frontend"] != selected_config(selection["selected"]).to_dict()
            or bundle["assets"]["checkpoint"]["sha256"] != selection["checkpoint_sha256"]):
        raise ValueError("Runtime policy does not match its frozen accuracy validation")
    root = Path(__file__).resolve().parents[1]
    for name, digest in selection["protected_artifacts"].items():
        path = Path(name)
        if not path.is_absolute():
            path = root / path
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f"Accuracy validation artifact changed before runtime: {name}")


def create_latency_bundle(baseline_path: Path, selection_path: Path, confirmation_path: Path,
                          output: Path, hop: int = 64) -> Path:
    from mona_runtime.engine import read_bundle
    if output.exists() or hop not in (64, 128):
        raise ValueError("Use a new diagnostic directory and a declared stride-aligned hop")
    baseline = read_bundle(baseline_path)
    selection = json.loads(selection_path.read_text())
    confirmation = json.loads(confirmation_path.read_text())
    if not selection["passed"] or not confirmation["passed"]:
        raise ValueError("Accuracy must pass before packaging a latency candidate")
    bundle = json.loads(json.dumps(baseline))
    for asset in bundle["assets"].values():
        asset["path"] = asset.pop("resolved")
    config = selected_config(selection["selected"])
    bundle.update(input_preprocessing=config.to_dict()["name"],
                  frontend=config.to_dict(),
                  inference_policy=POLICY.copy(), beam_size=selection["selected"]["beam"], hop_samples=hop,
                  live_qualified=False, qualification="development-latency-candidate-not-hardware-qualified",
                  baseline_bundle=dict(path=str(baseline_path.resolve()), sha256=sha256(baseline_path)),
                  latency_source_sha256={name: sha256(Path(__file__).with_name(name)) for name in (
                      "latency_runtime.py", "low_latency.py", "native_lm.py", "predictive_frontend.py", "engine.py", "input_contract.py")},
                  latency_evidence={key: dict(path=str(path.resolve()), sha256=sha256(path)) for key, path in (
                      ("selection", selection_path), ("confirmation", confirmation_path))})
    verify_policy(bundle)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "bundle.json"
    with path.open("x", encoding="utf-8") as file:
        json.dump(bundle, file, indent=2)
    return path
