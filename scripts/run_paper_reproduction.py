"""Original MONA matched controls, fail-closed efficacy gate, then exact continuation."""

import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_training_data import sha256
from kenlm_adapter import make_decoder
from mona_runtime.error_analysis import align_errors, greedy_ids, summarize
from mona_runtime.paper_data import PaperDataset, build_index
from mona_runtime.paper_recipe import build_original_model, original_definitions, paper_lr_multiplier, source_hashes
from prepared_data import PreparedEMGDataset
from scripts.calibrate_phone_decoder import paired_interval, split_group
from source_components import REPO, text_transform


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def move_batch(batch: dict, device: str = "cuda") -> dict:
    return {key: [item.to(device) if isinstance(item, torch.Tensor) else item for item in values]
            for key, values in batch.items()}


def assert_contract(lineage: dict, recipe_path: Path, dataset: PaperDataset) -> None:
    if (lineage["recipe_sha256"] != sha256(recipe_path)
            or lineage["source_sha256"] != source_hashes()
            or lineage["index_sha256"] != sha256(dataset.index_path)):
        raise ValueError("Validated source, recipe or dataset index changed")
    for name, digest in lineage["protected_artifacts"].items():
        if sha256(Path(name)) != digest:
            raise ValueError(f"Protected baseline/data/decoder artifact changed: {name}")


def checkpoint_save(path: Path, model, optimizer, scheduler, epoch: int,
                    step: int, lineage: dict) -> None:
    value = dict(model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                 optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), epoch=epoch,
                 step=step, lineage=lineage, torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all() if model.device.type == "cuda" else [], python_rng=random.getstate(),
                 # Primitive-only representation is supported by weights_only=True.
                 numpy_rng=[np.random.get_state()[0], np.random.get_state()[1].tolist(),
                            *np.random.get_state()[2:]])
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def checkpoint_load(path: Path, model, optimizer, scheduler, lineage: dict) -> dict:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["lineage"] != lineage:
        raise ValueError("Checkpoint lineage mismatch")
    model.load_state_dict(saved["model"], strict=True)
    optimizer.load_state_dict(saved["optimizer"])
    scheduler.load_state_dict(saved["scheduler"])
    torch.set_rng_state(saved["torch_rng"])
    if saved["cuda_rng"]:
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
    random.setstate(saved["python_rng"])
    rng = saved["numpy_rng"]
    np.random.set_state((rng[0], np.array(rng[1], dtype=np.uint32), *rng[2:]))
    return saved


def score_prediction(ident: str, reference: list[int], text: str, logits: np.ndarray,
                     decoder, codec) -> dict:
    predicted = greedy_ids(logits, 40)
    errors = align_errors(reference, predicted)
    errors.pop("operations")
    result = decoder(torch.from_numpy(logits.copy()).float()[None, ...])[0]
    transcript = " ".join(result[0].words).strip().lower() if result else ""
    words = codec.clean_text(text).split()
    hypothesis = codec.clean_text(transcript).split()
    word_errors = align_errors(words, hypothesis)
    return dict(id=ident, predicted=predicted, transcript=transcript, **errors,
                word_edits=word_errors["edits"], words=len(words))


def summary(rows: list[dict]) -> dict:
    value = summarize(rows)
    value.update(word_edits=sum(row["word_edits"] for row in rows), words=sum(row["words"] for row in rows))
    value["wer"] = value["word_edits"] / max(value["words"], 1)
    return value


def evaluate(model, dataset, positions: list[int], decoder, codec,
             include_words: bool = True, zero_input: bool = False) -> list[dict]:
    model.eval()
    rows = []
    precision = torch.autocast("cuda", dtype=torch.bfloat16) if model.device.type == "cuda" else nullcontext()
    with torch.inference_mode(), precision:
        for position in positions:
            item = dataset[position]
            signal = item["raw_emg"].to(model.device)[None]
            if zero_input:
                signal = torch.zeros_like(signal)
            logits = model.emg_forward(signal)[0][0].float().cpu().numpy()
            if include_words:
                row = score_prediction(item["id"], item["text_int"].tolist(), item["text"], logits, decoder, codec)
            else:
                predicted = greedy_ids(logits, 40)
                errors = align_errors(item["text_int"].tolist(), predicted)
                errors.pop("operations")
                row = dict(id=item["id"], predicted=predicted, **errors)
            rows.append(row)
    return rows


def efficacy_gates(recipe: dict, baseline_cal: dict, baseline_confirm: dict,
                   control_cal: dict, control_confirm: dict, candidate_cal: dict,
                   candidate_confirm: dict, intervals: list[dict], history: list[dict],
                   roundtrip: bool, training_per: float = 1.0,
                   zero_input_per: float = 0.0) -> dict[str, bool]:
    margin = recipe["minimum_per_improvement"]
    tail = history[-recipe["recent_validations"]:]
    return dict(
        completed_validation_budget=bool(history) and history[-1]["epoch"] + 1 == recipe["validation_epochs"],
        calibration_beats_existing_baseline=baseline_cal["per"] - candidate_cal["per"] >= margin,
        confirmation_beats_existing_baseline=baseline_confirm["per"] - candidate_confirm["per"] >= margin,
        calibration_beats_matched_control=control_cal["per"] - candidate_cal["per"] >= margin,
        confirmation_beats_matched_control=control_confirm["per"] - candidate_confirm["per"] >= margin,
        confirmation_intervals_negative=all(x["candidate_minus_baseline_95_interval"][1] < 0 for x in intervals),
        confirmation_wer_not_worse=candidate_confirm["wer"] <= min(baseline_confirm["wer"], control_confirm["wer"])
                                  + recipe["maximum_confirmation_wer_regression"],
        recent_nonempty=len(tail) == recipe["recent_validations"] and all(x["calibration"]["empty"] == 0 for x in tail),
        recent_no_regression=len(tail) == recipe["recent_validations"] and
            tail[-1]["calibration"]["per"] <= min(x["calibration"]["per"] for x in tail) + recipe["maximum_recent_per_regression"],
        confirmation_nonempty=candidate_confirm["empty"] == 0,
        confirmation_diverse=candidate_confirm["unique_predictions"] >= int(.9 * candidate_confirm["utterances"]),
        strict_checkpoint_optimizer_scheduler_rng_roundtrip=roundtrip,
        training_probe_learned=training_per < recipe["maximum_training_probe_per"],
        input_dependent=zero_input_per - training_per >= recipe["minimum_zero_input_per_gap"],
    )


def run(recipe_path: Path, output: Path, allow_continuation: bool) -> None:
    if output.exists():
        raise ValueError("Existing run: inspect; never overwrite, restart or implicitly resume")
    recipe = json.loads(recipe_path.read_text())
    if recipe["test_access"] or recipe["cloud_logging"]:
        raise ValueError("Test access/cloud logging are not authorized")
    if not torch.cuda.is_available():
        raise ValueError("CUDA is required for full-width validation")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    dataset = PaperDataset(recipe)
    # Original constant-batch policy: equal budget in every epoch and both arms.
    plans = [dataset.batches(epoch) for epoch in range(recipe["total_epochs"])]
    batch_count = min(map(len, plans))
    if batch_count < recipe["gradient_accumulation"]:
        raise ValueError("No valid original mixed-data batches")
    plans = [plan[:batch_count] for plan in plans]
    for plan in plans:
        if any(not any(dataset.items[i]["class"] == 0 for i in batch) for batch in plan):
            raise ValueError("A batch lacks a silent/parallel EMG example")
    codec = text_transform()
    dev = PreparedEMGDataset(Path(recipe["prepared"]), "dev", recipe["partition_profile"])
    diagnostic = json.loads(Path(recipe["baseline_diagnostic_index"]).read_text())
    prior_dev = {row["id"]: row for row in diagnostic["records"] if row["role"] == "dev"}
    eligible = [i for i, row in enumerate(dev.rows) if row["id"] in prior_dev]
    if len(eligible) != len(prior_dev):
        raise ValueError("Development comparison cohort changed")
    cal = [i for i in eligible if split_group(dev.rows[i]["text"], recipe["development_split_seed"],
                                             recipe["calibration_fraction"]) == "calibration"]
    confirm = [i for i in eligible if i not in cal]
    decoder, lm = make_decoder(REPO / "cmudict.txt", REPO / "lm.binary", dev.tokens,
        REPO / "kenlm/build/lib.win-amd64-cpython-310", recipe["lm_word_case"], recipe["beam_size"])
    protected = [Path(recipe["baseline_model"]), Path(recipe["baseline_diagnostic_index"]),
                 Path(recipe["prepared"]) / "provenance.json",
                 Path(recipe["prepared"]) / "manifest.json", Path(recipe["prepared"]) / "normalizers.npz",
                 Path(recipe["prepared"]) / "speech-source.sqlite", REPO / "lm.binary", REPO / "cmudict.txt"]
    lineage = dict(recipe_sha256=sha256(recipe_path), source_sha256=source_hashes(),
                   index_sha256=sha256(dataset.index_path),
                   protected_artifacts={str(p): sha256(p) for p in protected},
                   seed=recipe["seed"], updates_per_epoch=math.ceil(batch_count / recipe["gradient_accumulation"]),
                   batches_per_epoch=batch_count, train_counts=dict(Counter(x["class"] for x in dataset.items)),
                   calibration_ids=[dev.rows[i]["id"] for i in cal],
                   confirmation_ids=[dev.rows[i]["id"] for i in confirm],
                   final_test_access=False, cloud_logging=False)
    output.mkdir(parents=True)
    write_json(output / "lineage.json", lineage)
    write_json(output / "batch-plan-summary.json", {
        "batch_counts_before_minimum": [len(dataset.batches(e)) for e in range(3)],
        "constant_batches": batch_count,
        "first_epoch_class_counts": dict(Counter(dataset.items[i]["class"] for b in plans[0] for i in b)),
        "excluded_above_budget": [entry.get("id", f"speech:{entry.get('source_index')}")
                                  for entry in dataset.items if entry["length"] > recipe["max_raw_budget"] // 8]})
    baseline = []
    for i in eligible:
        row = dev.rows[i]
        cached = prior_dev[row["id"]]
        if cached["reference"] != row["text_int"]:
            raise ValueError("Frozen phone reference changed")
        with np.load(cached["cache"], allow_pickle=False) as data:
            baseline.append(score_prediction(row["id"], row["text_int"], row["text"], data["log_probs"], decoder, codec))
    write_json(output / "existing-baseline.json", {"rows": baseline, "summary": summary(baseline),
               "note": "Cached original acoustic emissions; identical lexical beam150 and frozen references."})
    cal_ids = set(lineage["calibration_ids"])
    baseline_cal = summary([row for row in baseline if row["id"] in cal_ids])
    baseline_confirmation = [row for row in baseline if row["id"] not in cal_ids]
    protected.extend(Path(row["cache"]) for row in prior_dev.values())
    lineage["protected_artifacts"] = {str(p): sha256(p) for p in protected}
    write_json(output / "lineage.json", lineage)
    all_results = {}
    selected_state = None
    for arm in recipe["validation_arms"]:
        torch.manual_seed(recipe["seed"])
        torch.cuda.manual_seed_all(recipe["seed"])
        random.seed(recipe["seed"])
        np.random.seed(recipe["seed"])
        model = build_original_model(recipe, lineage["updates_per_epoch"]).cuda()
        model.audio_lambda = 1.0 if arm == "paper_crosscon_dtw" else 0.0
        model.use_crossCon = arm == "paper_crosscon_dtw"
        optimizer = torch.optim.AdamW(model.parameters(), lr=recipe["learning_rate"], weight_decay=recipe["weight_decay"])
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: paper_lr_multiplier(
            step, recipe["warmup_steps"], lineage["updates_per_epoch"]))
        history, step = [], 0
        arm_path = output / arm
        arm_path.mkdir()

        def train_epoch(epoch: int) -> None:
            nonlocal step
            model.train()
            optimizer.zero_grad(set_to_none=True)
            started = time.perf_counter()
            totals = Counter()
            for batch_index, positions in enumerate(plans[epoch]):
                items = [dataset[i] for i in positions]
                batch = move_batch(original_definitions()["collate_gaddy_or_speech"](items))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    values = model(batch)
                    terms = model.calc_loss(**values)
                    loss = terms["loss"] / recipe["gradient_accumulation"]
                if not torch.isfinite(loss):
                    raise ValueError(f"Nonfinite original objective: {arm}/{epoch}/{batch_index}")
                loss.backward()
                for key in ("loss", "emg_ctc_loss", "audio_ctc_loss", "cross_contrastive_loss"):
                    totals[key] += float(torch.as_tensor(terms[key]).detach())
                if (batch_index + 1) % recipe["gradient_accumulation"] == 0 or batch_index + 1 == batch_count:
                    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                        raise ValueError("Nonfinite gradient; preserve run and stop")
                    torch.nn.utils.clip_grad_norm_(model.parameters(), recipe["gradient_clip_norm"],
                                                   error_if_nonfinite=True)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                if batch_index % 10 == 0:
                    print(json.dumps(dict(stage="optimization", arm=arm, epoch=epoch, batch=batch_index,
                        step=step, loss=float(loss.detach()) * recipe["gradient_accumulation"],
                        lr=optimizer.param_groups[0]["lr"], cuda_peak_mib=torch.cuda.max_memory_allocated() / 1024 ** 2,
                        cached_mib=dataset.cached_bytes / 1024 ** 2)), flush=True)
                del loss, values, terms, batch
            print(json.dumps(dict(stage="epoch_complete", arm=arm, epoch=epoch, step=step,
                  seconds=time.perf_counter() - started,
                  losses={k: v / batch_count for k, v in totals.items()})), flush=True)

        for epoch in range(recipe["validation_epochs"]):
            train_epoch(epoch)
            checkpoint_save(arm_path / "last.pt", model, optimizer, scheduler, epoch, step, lineage)
            if (epoch + 1) % recipe["validation_every_epochs"] == 0:
                rows = evaluate(model, dev, cal, decoder, codec)
                metrics = summary(rows)
                history.append(dict(epoch=epoch, step=step, calibration=metrics))
                write_json(arm_path / "history.json", {"history": history})
                print(json.dumps(dict(stage="development", arm=arm, epoch=epoch, metrics=metrics)), flush=True)
                # Guard after warmup without hiding failures or switching architecture.
                if step >= recipe["warmup_steps"] and len(history) >= 3 and all(
                        h["calibration"]["empty"] == len(cal) for h in history[-3:]):
                    raise ValueError("Persistent blank collapse in the original recipe; full training withheld")
        assert_contract(lineage, recipe_path, dataset)
        before = evaluate(model, dev, cal[:3], decoder, codec)
        state = checkpoint_load(arm_path / "last.pt", model, optimizer, scheduler, lineage)
        after = evaluate(model, dev, cal[:3], decoder, codec)
        roundtrip = before == after and state["step"] == step and scheduler.last_epoch == step and bool(optimizer.state)
        confirmation = evaluate(model, dev, confirm, decoder, codec)
        probe_rng = random.Random(recipe["seed"] + 101)
        probe_positions = []
        for category, count in ((0, 16), (1, 48)):
            pool = [i for i, entry in enumerate(dataset.items) if entry["class"] == category
                    and entry["length"] <= recipe["max_raw_budget"] // 8]
            probe_positions.extend(probe_rng.sample(pool, min(count, len(pool))))
        training_probe = summarize(evaluate(model, dataset, probe_positions, decoder, codec, include_words=False))
        zero_probe = summarize(evaluate(model, dataset, probe_positions, decoder, codec,
                                       include_words=False, zero_input=True))
        all_results[arm] = dict(history=history, calibration=history[-1]["calibration"],
            confirmation=summary(confirmation), confirmation_rows=confirmation, roundtrip=roundtrip,
            training_probe=training_probe, zero_input_probe=zero_probe)
        write_json(arm_path / "validation.json", all_results[arm])
        if arm == "paper_crosscon_dtw":
            selected_state = (model, optimizer, scheduler, step, train_epoch, arm_path)
        else:
            del model, optimizer, scheduler
            gc.collect()
            torch.cuda.empty_cache()
    candidate, control = (all_results[name] for name in ("paper_crosscon_dtw", "paper_emg_ctc"))
    intervals = [paired_interval(base, candidate["confirmation_rows"], recipe["seed"], recipe["bootstrap_replicates"])
                 for base in (baseline_confirmation, control["confirmation_rows"])]
    gates = efficacy_gates(recipe, baseline_cal, summary(baseline_confirmation), control["calibration"],
        control["confirmation"], candidate["calibration"], candidate["confirmation"], intervals,
        candidate["history"], candidate["roundtrip"], candidate["training_probe"]["per"],
        candidate["zero_input_probe"]["per"])
    assert_contract(lineage, recipe_path, dataset)
    gates["source_recipe_data_and_baseline_unchanged"] = True
    gate = dict(passed=all(gates.values()), gates=gates, lineage=lineage, results=all_results,
                baseline_calibration=baseline_cal, baseline_confirmation=summary(baseline_confirmation),
                intervals=intervals, confirmation_is_reused_development_not_final_test=True,
                created_utc=datetime.now(timezone.utc).isoformat(), full_training_started=False)
    write_json(output / "gate.json", gate)
    print(json.dumps(dict(stage="efficacy_gate", passed=gate["passed"], gates=gates)), flush=True)
    if not gate["passed"] or not allow_continuation:
        return
    model, optimizer, scheduler, step, train_epoch, arm_path = selected_state
    # Continue the verified LAST state, not a fresh model or a cherry-picked epoch.
    state = checkpoint_load(arm_path / "last.pt", model, optimizer, scheduler, lineage)
    if state["epoch"] + 1 != recipe["validation_epochs"]:
        raise ValueError("Unexpected continuation epoch")
    gate["full_training_started"] = True
    write_json(output / "gate.json", gate)
    best_wer = (candidate["calibration"]["word_edits"] + candidate["confirmation"]["word_edits"]) / (
        candidate["calibration"]["words"] + candidate["confirmation"]["words"])
    checkpoint_save(arm_path / "best.pt", model, optimizer, scheduler,
                    recipe["validation_epochs"] - 1, step, lineage)
    for epoch in range(recipe["validation_epochs"], recipe["total_epochs"]):
        assert_contract(lineage, recipe_path, dataset)
        train_epoch(epoch)
        rows = evaluate(model, dev, eligible, decoder, codec)
        metrics = summary(rows)
        if metrics["empty"] == len(eligible):
            checkpoint_save(arm_path / "collapse.pt", model, optimizer, scheduler, epoch, step, lineage)
            raise ValueError("Full continuation collapsed; no automatic restart")
        checkpoint_save(arm_path / "last.pt", model, optimizer, scheduler, epoch, step, lineage)
        if metrics["wer"] < best_wer:
            best_wer = metrics["wer"]
            checkpoint_save(arm_path / "best.pt", model, optimizer, scheduler, epoch, step, lineage)
        with (output / "continuation.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(epoch=epoch, step=step, metrics=metrics)) + "\n")
    write_json(output / "completed.json", dict(epochs=recipe["total_epochs"], step=step,
               final_test_access=False, live_qualified=False, best_development_wer=best_wer))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/paper-reproduction-v1.json"))
    parser.add_argument("--prepare-index", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--continue-if-passed", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.prepare_index:
        result = build_index(json.loads(args.config.read_text()))
        print(json.dumps(dict(stage="index_complete", emg=result["train_emg_count"], speech=result["train_speech_count"])), flush=True)
        return 0
    if args.output is None:
        parser.error("--output is required for validation/training")
    try:
        run(args.config, args.output, args.continue_if_passed)
    except Exception as error:
        if args.output.exists():
            write_json(args.output / "failure.json", dict(error_type=type(error).__name__, error=str(error),
                       full_training_authorized_by_failure=False, utc=datetime.now(timezone.utc).isoformat()))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
