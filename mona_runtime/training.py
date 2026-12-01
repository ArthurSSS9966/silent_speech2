"""Unified local/VM Lightning entry point with auditable data and resume contracts."""

import argparse
from copy import deepcopy
import hashlib
import importlib.metadata
import json
import logging
import math
import os
import random
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
from numba import jit
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
import torchmetrics

from audit_training_data import sha256
from mona_cpu import MONACPU
from mona_runtime.stream import CausalPreprocessor
from prepared_data import PreparedEMGDataset
from prepare_training import validate_targets
from source_components import REPO, compile_definitions
from train_mona_smoke import edit_distance, greedy_phones
from mona_runtime.personal import PersonalTrainingDataset


def source_losses() -> dict:
    namespace = {"torch": torch, "np": np, "torchmetrics": torchmetrics, "logging": logging, "jit": jit}
    compile_definitions(REPO / "contrastive.py", {"infoNCE_masks", "supNCE_mask",
        "nobatch_cross_contrastive_loss", "supervised_contrastive_loss"}, namespace)
    compile_definitions(REPO / "align.py", {"time_warp", "align_from_distances"}, namespace)
    return namespace


def config_contract(config: dict) -> str:
    stable = {k: v for k, v in config.items() if k not in {"epochs", "accelerator", "devices", "precision", "workers", "asset_roots"}}
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()


def is_full_training_cohort(config: dict) -> bool:
    """Identify an uncapped training partition, including explicit-ID subsets."""
    return not bool(config.get("train_limit") or config.get("train_ids"))


def learning_rate_multiplier(step: int, warmup: int, schedule: str = "constant") -> float:
    """Warm up by optimizer updates; optionally decay without an epoch-budget dependency."""
    if schedule not in {"constant", "inverse_sqrt"}:
        raise ValueError(f"Unknown learning-rate schedule: {schedule}")
    update = step + 1
    warmup = max(1, warmup)
    if update <= warmup:
        return update / warmup
    return math.sqrt(warmup / update) if schedule == "inverse_sqrt" else 1.0


class TrainingDataset(PreparedEMGDataset):
    def __init__(self, prepared: Path, role: str, config: dict, limit: int = 0) -> None:
        super().__init__(prepared, role)
        self.config = config
        window = config["window_samples"]
        self.excluded_long_ids = [r["id"] for r in self.rows if max(
            r["shape"][0], (r.get("paired_voiced") or r)["shape"][0]) * 0.68906 > window]
        excluded = set(self.excluded_long_ids)
        self.rows = [r for r in self.rows if r["id"] not in excluded]
        cohort = config.get(f"{role}_ids")
        if cohort is not None:
            available = {r["id"] for r in self.rows}
            if not cohort or len(set(cohort)) != len(cohort) or not set(cohort) <= available:
                raise ValueError("Explicit cohort must contain unique eligible IDs from its own partition")
            wanted = set(cohort)
            self.rows = [r for r in self.rows if r["id"] in wanted]
        if limit:
            self.rows = sorted(self.rows, key=lambda r: (len(r["text_int"]), r["id"]))[:limit]
        if not self.rows:
            raise ValueError("No eligible examples; check window and cohort limits")

    def _causal_raw(self, row: dict) -> torch.Tensor:
        relative = Path(row["id"])
        name = relative.stem.removesuffix("_info") + "_emg.npy"
        path = self.root / relative.parent / name
        if sha256(path) != row["files"]["emg"]["sha256"]:
            raise ValueError("Raw data hash changed")
        raw = np.load(path, allow_pickle=False)
        out = CausalPreprocessor().process(raw)
        out = out[:len(out) // 8 * 8]
        return torch.from_numpy(out)

    def __getitem__(self, index: int) -> dict:
        item = super().__getitem__(index)
        row = self.rows[index]
        if self.config["preprocessing"] == "causal-v1":
            item["raw_emg"] = self._causal_raw(row)
            if row["paired_voiced"]:
                item["parallel_voiced_raw_emg"] = self._causal_raw(row["paired_voiced"])
        validate_targets(item["text_int"].tolist(), len(item["raw_emg"]) // 8, self.blank_id)
        return item


def collate_examples(items: list[dict]) -> list[dict]:
    return items


class TrainingNetwork(MONACPU):
    def branch(self, x: torch.Tensor, lengths: torch.Tensor, audio: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        prefix = "audio" if audio else "emg"
        z = getattr(self, prefix + "_conv_blocks")(x.transpose(1, 2)).transpose(1, 2)
        z = getattr(self, prefix + "_latent_linear")(z)
        z = getattr(self, prefix + "_latent_norm")(z.transpose(1, 2)).transpose(1, 2)
        out_lengths = lengths if audio else (lengths + 7) // 8
        mask = torch.arange(z.shape[1], device=z.device)[None, :] >= out_lengths[:, None]
        encoded = self.transformer(z.transpose(0, 1), src_key_padding_mask=mask).transpose(0, 1)
        return z, F.log_softmax(self.w_out(encoded), dim=-1)


class MONATrainingModule(pl.LightningModule):
    def __init__(self, config: dict, tokens: list[str], data_hash: str) -> None:
        super().__init__()
        self.config = deepcopy(config)
        self.tokens = tokens
        self.data_hash = data_hash
        self.contract = config_contract(config)
        self.network = TrainingNetwork(config["model"])
        for module in self.network.modules():
            if isinstance(module, nn.Dropout):
                module.p = config["dropout"]
        self.loss_functions = source_losses()
        self.ctc = nn.CTCLoss(blank=len(tokens) - 1, zero_infinity=False)
        self.save_hyperparameters({"config": config, "tokens": tokens, "data_hash": data_hash})
        self.val_edits = 0
        self.val_phones = 0
        self.val_utterances = 0
        self.val_empty = 0
        self.val_frames = 0
        self.val_blank_frames = 0
        self.val_blank_probability = 0.0
        self.collapse_streak = 0
        self.pending_cuda_rng = None

    def ctc_loss(self, prediction: torch.Tensor, targets: torch.Tensor,
                 input_lengths: torch.Tensor, target_lengths: torch.Tensor) -> torch.Tensor:
        # CPU CTC avoids the nondeterministic CUDA backward path with blank=40.
        # Autograd copies gradients back to the model device normally.
        return self.ctc(prediction.transpose(0, 1).float().cpu(), targets.cpu(),
                        input_lengths.cpu(), target_lengths.cpu()).to(self.device)

    def _pad(self, arrays: list[torch.Tensor], maximum: int) -> tuple[torch.Tensor, torch.Tensor]:
        lengths = torch.tensor([len(x) for x in arrays], device=self.device)
        if (lengths > maximum).any() or (lengths < 1).any():
            raise ValueError("Example exceeds frozen window; never silently truncate targets")
        padded = torch.stack([F.pad(x, (0, 0, 0, maximum - len(x))) for x in arrays])
        return padded, lengths

    def objective(self, batch: list[dict]) -> tuple[dict, torch.Tensor, torch.Tensor]:
        x, lengths = self._pad([r["raw_emg"] for r in batch], self.config["window_samples"])
        z, pred = self.network.branch(x, lengths)
        target = torch.cat([r["text_int"] for r in batch])
        target_lengths = torch.tensor([len(r["text_int"]) for r in batch], device=self.device)
        for r, count in zip(batch, lengths.tolist()):
            validate_targets(r["text_int"].tolist(), count // 8, len(self.tokens) - 1)
        emg_loss = self.ctc_loss(pred, target, lengths // 8, target_lengths)
        zero = emg_loss * 0
        terms = {"emg_ctc": emg_loss, "audio_ctc": zero, "crossCon": zero, "supTcon": zero}
        weights = self.config["loss_weights"]
        if any(weights[k] > 0 for k in ("audio_ctc", "crossCon", "supTcon")):
            audio_arrays = [r.get("parallel_voiced_audio_features", r["audio_features"]) for r in batch]
            audio_x, audio_lengths = self._pad(audio_arrays, self.config["window_samples"] // 8)
            az, apred = self.network.branch(audio_x, audio_lengths, audio=True)
            terms["audio_ctc"] = self.ctc_loss(apred, target, audio_lengths, target_lengths)
            matched_e, matched_a, labels = [], [], []
            for i, row in enumerate(batch):
                count = int(lengths[i] // 8)
                audio_count = int(audio_lengths[i])
                e = z[i, :count]
                a = az[i, :audio_count]
                if row["silent"] and "parallel_voiced_raw_emg" in row:
                    voiced_x, voiced_length = self._pad([row["parallel_voiced_raw_emg"]], self.config["window_samples"])
                    vz, _ = self.network.branch(voiced_x, voiced_length)
                    v = vz[0, :int(voiced_length[0] // 8)]
                    costs = torch.cdist(e.detach().float(), v.detach().float()).cpu().numpy()
                    mapping = self.loss_functions["align_from_distances"](costs)
                    mapping = torch.tensor(mapping, dtype=torch.long, device=self.device).clamp(max=audio_count - 1)
                else:
                    count = min(count, audio_count)
                    e = e[:count]
                    mapping = torch.arange(count, device=self.device)
                a = a[mapping]
                phone = row["phonemes"][mapping.clamp(max=len(row["phonemes"]) - 1)]
                matched_e.append(e)
                matched_a.append(a)
                labels.append(phone)
            e, a, phone = torch.cat(matched_e).float(), torch.cat(matched_a).float(), torch.cat(labels)
            cap = self.config["contrastive_frame_cap"]
            index = torch.linspace(0, len(e) - 1, min(cap, len(e)), device=self.device).long()
            e, a, phone = e[index], a[index], phone[index]
            if weights["crossCon"] and len(e) >= 2:
                terms["crossCon"] = self.loss_functions["nobatch_cross_contrastive_loss"](e, a, device=self.device)
            known = phone >= 0
            if weights["supTcon"] and known.any():
                embeddings = torch.cat([e[known], a[known]])
                classes = torch.cat([phone[known], phone[known]])
                terms["supTcon"] = self.loss_functions["supervised_contrastive_loss"](embeddings, classes, device=self.device)
        terms["loss"] = sum(weights[k] * v for k, v in terms.items())
        if any(not torch.isfinite(v) for v in terms.values()):
            raise ValueError("Non-finite objective component")
        return terms, pred, lengths

    def training_step(self, batch: list[dict], batch_idx: int) -> torch.Tensor:
        terms, predictions, lengths = self.objective(batch)
        self.log_dict({"train_" + k: v for k, v in terms.items()}, batch_size=len(batch))
        if self.config.get("optimization_diagnostics", False):
            with torch.no_grad():
                errors, phones, empty, blanks, frames = 0, 0, 0, 0, 0
                for row, pred, length in zip(batch, predictions, lengths.tolist()):
                    valid = pred[:length // 8].float()
                    output = greedy_phones(valid, len(self.tokens) - 1)
                    target = row["text_int"].tolist()
                    errors += edit_distance(target, output)
                    phones += len(target)
                    empty += not bool(output)
                    blanks += int((valid.argmax(-1) == len(self.tokens) - 1).sum())
                    frames += len(valid)
                self.log_dict({"train_per_dropout": errors / max(1, phones),
                               "train_empty_fraction": empty / len(batch),
                               "train_blank_fraction": blanks / max(1, frames),
                               "learning_rate": self.optimizers().param_groups[0]["lr"]},
                              batch_size=len(batch))
        return terms["loss"]

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        if self.config.get("optimization_diagnostics", False):
            values = [p.grad.detach().float().norm() for p in self.parameters() if p.grad is not None]
            self.log("gradient_norm_unclipped", torch.stack(values).norm())
            gradient = self.network.emg_conv_blocks[0].conv1.weight.grad
            self.log("first_conv_gradient", gradient.detach().float().norm())

    def on_validation_epoch_start(self) -> None:
        self.val_edits = 0
        self.val_phones = 0
        self.val_utterances = 0
        self.val_empty = 0
        self.val_frames = 0
        self.val_blank_frames = 0
        self.val_blank_probability = 0.0

    def validation_step(self, batch: list[dict], batch_idx: int) -> None:
        x, lengths = self._pad([r["raw_emg"] for r in batch], self.config["window_samples"])
        prediction = self.network(x, lengths)
        for row, logits, length in zip(batch, prediction, lengths.tolist()):
            target = row["text_int"].tolist()
            valid = logits[:length // 8].float()
            phones = greedy_phones(valid, len(self.tokens) - 1)
            self.val_edits += edit_distance(target, phones)
            self.val_phones += len(target)
            self.val_utterances += 1
            self.val_empty += not bool(phones)
            self.val_frames += len(valid)
            self.val_blank_frames += int((valid.argmax(-1) == len(self.tokens) - 1).sum())
            self.val_blank_probability += float(valid[:, -1].exp().sum())

    def update_collapse_guard(self, empty: int, utterances: int, epoch: int,
                              step: int | None = None) -> None:
        guard = self.config.get("collapse_guard", {})
        eligible = (epoch + 1 >= guard.get("start_epoch", 3)
                    and (step is None or step >= self.config.get("warmup_steps", 0)))
        self.collapse_streak = self.collapse_streak + 1 if eligible and utterances > 0 and empty == utterances else 0
        if guard.get("patience", 0) > 0 and self.collapse_streak >= guard["patience"]:
            raise RuntimeError(f"CTC collapse guard: all {utterances} development predictions empty "
                               f"for {self.collapse_streak} consecutive eligible validations")

    def on_validation_epoch_end(self) -> None:
        counts = torch.tensor([self.val_edits, self.val_phones, self.val_empty, self.val_utterances,
                               self.val_blank_frames, self.val_frames, self.val_blank_probability],
                              dtype=torch.float64, device=self.device)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(counts)
        self.log("val_per", counts[0] / counts[1].clamp(min=1), sync_dist=False)
        self.log("val_empty_fraction", counts[2] / counts[3].clamp(min=1), sync_dist=False)
        self.log("val_blank_fraction", counts[4] / counts[5].clamp(min=1), sync_dist=False)
        self.log("val_blank_probability", counts[6] / counts[5].clamp(min=1), sync_dist=False)
        if not self.trainer.sanity_checking:
            try:
                self.update_collapse_guard(int(counts[2]), int(counts[3]), self.current_epoch, self.global_step)
            except RuntimeError:
                root = Path(self.trainer.default_root_dir)
                self.trainer.save_checkpoint(root / f"collapse-epoch-{self.current_epoch:03d}.ckpt")
                if self.trainer.is_global_zero:
                    (root / "collapse.json").write_text(json.dumps({
                        "epoch": self.current_epoch, "global_step": self.global_step,
                        "empty_utterances": int(counts[2]), "utterances": int(counts[3]),
                        "blank_probability": float(counts[6] / counts[5].clamp(min=1)),
                        "consecutive_empty_validations": self.collapse_streak,
                        "quality_passed": False}, indent=2), encoding="utf-8")
                raise

    def configure_optimizers(self) -> dict:
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.config["learning_rate"],
                                      weight_decay=self.config["weight_decay"])
        warmup = self.config["warmup_steps"]
        schedule = self.config.get("lr_schedule", "constant")
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: learning_rate_multiplier(step, warmup, schedule))
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["run_contract"] = {"config": self.contract, "data": self.data_hash}
        checkpoint["collapse_streak"] = self.collapse_streak
        state = np.random.get_state()
        checkpoint["rng_state"] = {"torch": torch.get_rng_state(), "python": random.getstate(),
            "numpy": [state[0], state[1].tolist(), state[2], state[3], state[4]],
            "cuda": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None}

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        if checkpoint.get("run_contract") != {"config": self.contract, "data": self.data_hash}:
            raise ValueError("Resume configuration or data contract differs")
        self.collapse_streak = checkpoint.get("collapse_streak", 0)
        if "rng_state" in checkpoint:
            state = checkpoint["rng_state"]
            torch.set_rng_state(state["torch"].cpu())
            random.setstate(state["python"])
            n = state["numpy"]
            np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
            self.pending_cuda_rng = state["cuda"]

    def on_fit_start(self) -> None:
        if self.pending_cuda_rng is not None and self.device.type == "cuda":
            torch.cuda.set_rng_state(self.pending_cuda_rng.cpu(), self.device)


def provenance(config: dict, prepared: Path, train: TrainingDataset, dev: TrainingDataset) -> dict:
    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", "-c", f"safe.directory={REPO.as_posix()}", *args], cwd=REPO)
    source = list((REPO / "mona_runtime").glob("*.py")) + [REPO / x for x in (
        "mona_cpu.py", "transformer.py", "prepared_data.py", "safe_assets.py", "contrastive.py", "align.py")]
    return {"config": config, "source_commit": git("rev-parse", "HEAD").decode().strip(),
            "working_diff_sha256": hashlib.sha256(git("diff", "HEAD")).hexdigest(),
            "source_sha256": {str(x.relative_to(REPO)): sha256(x) for x in source},
            "environment": sorted([{"name": d.metadata["Name"], "version": d.version}
                                  for d in importlib.metadata.distributions()], key=lambda d: d["name"].lower()),
            "data_sha256": sha256(prepared / "provenance.json"),
            "train_ids": [r["id"] for r in train.rows], "dev_ids": [r["id"] for r in dev.rows],
            "excluded_long_train_ids": train.excluded_long_ids,
            "excluded_long_dev_ids": dev.excluded_long_ids,
            "scope": "New source-grounded recipe, not recovered historical run or paper-equivalent result"}


def main() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--loss-mode", choices=["ctc", "cross", "supervised", "joint"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--wandb-offline", action="store_true")
    parser.add_argument("--initialize", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.resume and args.initialize:
        parser.error("Resume and new-cohort weight initialization are different operations")
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error("Epoch count must be positive")
        config["epochs"] = args.epochs
    if args.loss_mode:
        config["loss_weights"] = {"emg_ctc": 1.0, "audio_ctc": float(args.loss_mode != "ctc"),
                                  "crossCon": float(args.loss_mode in {"cross", "joint"}),
                                  "supTcon": 0.1 if args.loss_mode in {"supervised", "joint"} else 0.0}
    if args.output.exists() and not args.resume:
        parser.error("Use a new run directory or an explicit compatible resume checkpoint")
    if not args.dry_run and config["accelerator"] == "gpu" and not torch.cuda.is_available():
        parser.error("CUDA training runtime unavailable; use the documented CUDA environment")
    if not args.dry_run and config["accelerator"] == "gpu":
        free = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
        if min(int(x.strip()) for x in free.splitlines()) < config.get("minimum_free_gpu_mib", 18000):
            parser.error("Insufficient free GPU memory; existing processes are never stopped automatically")
    pl.seed_everything(config["seed"], workers=True)
    torch.set_num_threads(config.get("threads", 4))
    manifest = json.loads((args.prepared / "manifest.json").read_text())
    dataset_class = PersonalTrainingDataset if manifest.get("schema_version") == 2 else TrainingDataset
    train = dataset_class(args.prepared, "train", config, config.get("train_limit", 0))
    dev = dataset_class(args.prepared, "dev", config, config.get("dev_limit", 0))
    model = MONATrainingModule(config, train.tokens, sha256(args.prepared / "provenance.json"))
    if args.initialize:
        initial = torch.load(args.initialize, map_location="cpu", weights_only=True)
        if initial.get("preprocessing") != config["preprocessing"] or initial["tokens"] != train.tokens:
            raise ValueError("Fine-tuning initialization requires matching causal frontend and vocabulary")
        model.network.load_state_dict(initial["state_dict"], strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    lineage = provenance(config, args.prepared, train, dev)
    lineage["initial_checkpoint_sha256"] = sha256(args.initialize) if args.initialize else None
    (args.output / f"provenance-epochs-{config['epochs']}.json").write_text(json.dumps(lineage, indent=2), encoding="utf-8")
    if args.dry_run:
        print(json.dumps({"dry_run": True, "train_examples": len(train), "dev_examples": len(dev),
                          "gpu_training_launched": False}))
        return
    checkpoint = ModelCheckpoint(dirpath=args.output / "checkpoints", monitor="val_per", mode="min", save_last=True)
    loggers = [CSVLogger(str(args.output), name="metrics")]
    if args.wandb_offline:
        from pytorch_lightning.loggers import WandbLogger
        os.environ["WANDB_MODE"] = "offline"
        os.environ["WANDB_ERROR_REPORTING"] = "false"
        os.environ["WANDB_DISABLE_GIT"] = "true"
        os.environ["WANDB_DISABLE_CODE"] = "true"
        os.environ["WANDB_CACHE_DIR"] = str((args.output / "wandb-cache").resolve())
        loggers.append(WandbLogger(project="mona-local", save_dir=str(args.output), offline=True, log_model=False))
    trainer = pl.Trainer(max_epochs=config["epochs"], accelerator=config["accelerator"],
        default_root_dir=str(args.output.resolve()),
        devices=config["devices"], precision=config["precision"], deterministic=True,
        logger=loggers, callbacks=[checkpoint],
        gradient_clip_val=1.0, enable_model_summary=False, num_sanity_val_steps=0, log_every_n_steps=1)
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.on_load_checkpoint(saved)
    trainer.fit(model,
        DataLoader(train, batch_size=config["batch_size"], shuffle=config.get("shuffle_train", False),
                   num_workers=config["workers"], collate_fn=collate_examples),
        DataLoader(dev, batch_size=config["batch_size"], shuffle=False,
                   num_workers=config["workers"], collate_fn=collate_examples),
        ckpt_path=str(args.resume) if args.resume else None)
    best = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=True)
    state = {key.removeprefix("network."): value for key, value in best["state_dict"].items()
             if key.startswith("network.")}
    exported = args.output / "model.pt"
    torch.save({"state_dict": state, "config": config["model"], "tokens": train.tokens,
                "window_samples": config["window_samples"],
                "preprocessing": config["preprocessing"], "run_contract": model.contract,
                "data_sha256": model.data_hash}, exported)
    (args.output / "result.json").write_text(json.dumps({"global_step": trainer.global_step,
        "best_checkpoint": checkpoint.best_model_path, "best_dev_per": float(checkpoint.best_model_score),
        "export_sha256": sha256(exported), "resume": str(args.resume) if args.resume else None,
        "train_examples": len(train), "dev_examples": len(dev),
        "full_training": is_full_training_cohort(config), "live_qualified": False}, indent=2))


if __name__ == "__main__":
    main()
