"""Decode a declared training diagnostic with its exact prepared input contract."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from audit_training_data import sha256
from kenlm_adapter import make_decoder
from mona_cpu import MONACPU
from prepared_data import PreparedEMGDataset
from source_components import REPO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--id")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    evidence = json.loads((args.model_dir / "report.json").read_text())
    checkpoint_path = args.model_dir / "model.pt"
    if not evidence["passed"] or sha256(checkpoint_path) != evidence["checkpoint_sha256"]:
        raise ValueError("Model is not the passed diagnostic checkpoint")
    if sha256(args.prepared / "manifest.json") != evidence["prepared_manifest_sha256"]:
        raise ValueError("Training and inference data contracts differ")
    dataset = PreparedEMGDataset(args.prepared, "train")
    ident = args.id or evidence["target_checks"][0]["id"]
    if ident not in {x["id"] for x in evidence["target_checks"]}:
        raise ValueError("This command is restricted to declared inspected training diagnostics")
    index = next(i for i, row in enumerate(dataset.rows) if row["id"] == ident)
    sample = dataset[index]
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["tokens"] != dataset.tokens:
        raise ValueError("Checkpoint and dataset token order differ")
    model = MONACPU(checkpoint["config"]).eval()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    window = max(x["input_frames"] for x in evidence["target_checks"]) * 8
    raw = sample["raw_emg"]
    if len(raw) > window:
        raise ValueError("Sample exceeds the fixed diagnostic input window")
    padded = F.pad(raw, (0, 0, 0, window - len(raw)))
    with torch.inference_mode():
        emissions = model(padded.unsqueeze(0), torch.tensor([len(raw)]))[:, :len(raw) // 8].contiguous()
    decoder, lm = make_decoder(REPO / "cmudict.txt", REPO / "lm.binary", dataset.tokens,
                               REPO / "kenlm/build/lib.win-amd64-cpython-310", "lower")
    hypotheses = decoder(emissions)
    collapsed = torch.unique_consecutive(emissions[0].argmax(-1)).tolist()
    predicted = [x for x in collapsed if x != dataset.blank_id]
    report = {"scope": "Previously inspected training diagnostic only; not held-out WER or live speech",
              "id": ident, "reference": sample["text"],
              "transcript": " ".join(hypotheses[0][0].words) if hypotheses[0] else "",
              "greedy_phone_tokens": [dataset.tokens[x] for x in predicted],
              "greedy_matches_training_target": predicted == sample["text_int"].tolist(),
              "checkpoint_sha256": evidence["checkpoint_sha256"],
              "manifest_sha256": evidence["prepared_manifest_sha256"],
              "preprocessing": {"neighbor_context": False, "input_window_samples": window,
                                "raw_length": len(raw), "attention_padding_mask": True},
              "lm_coverage": lm.coverage(), "decoder_limitations": "Existing trie homophone-label-limit warnings remain"}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"id": ident, "reference": sample["text"], "transcript": report["transcript"],
                      "phones_exact": report["greedy_matches_training_target"]}), flush=True)


if __name__ == "__main__":
    main()
