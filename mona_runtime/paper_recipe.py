"""Original MONA definitions with isolated, parity-tested Windows/memory adapters."""

from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
import logging
import os
import random
from typing import Any, List, Tuple, Union

from numba import jit
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
import torchmetrics
from pytorch_lightning.profilers import PassThroughProfiler

from source_components import REPO, compile_definitions, text_transform
from transformer import TransformerEncoderLayer


def exact_chunked_crosscon(x: torch.Tensor, y: torch.Tensor, cos_sim=None,
                          temperature: float = 0.1, device=None,
                          row_chunk: int = 128) -> torch.Tensor:
    """Retain every negative and the local source's positive-excluding denominator.

    Chunk/checkpoint rows, not the candidate set. The local implementation excludes
    both self and the positive from its denominator (unlike the equation printed
    in the paper). Preserve that implementation and test value AND gradient parity.
    """
    if x.shape != y.shape or x.ndim != 2 or len(x) < 2 or row_chunk < 1:
        raise ValueError("CrossCon requires at least two matched frames")
    z = torch.cat([x, y])
    z = F.normalize(z, dim=1)
    count, half = len(z), len(x)

    def block(all_z: torch.Tensor, start: int, stop: int) -> torch.Tensor:
        rows = torch.arange(start, stop, device=z.device)
        positives = (rows + half) % count
        scores = (all_z[start:stop] @ all_z.T) / temperature
        if cos_sim is not None:
            scores = cos_sim[start:stop] / temperature
        mask = torch.ones_like(scores, dtype=torch.bool)
        mask[torch.arange(stop - start), rows] = False
        mask[torch.arange(stop - start), positives] = False
        denominator = torch.logsumexp(scores.masked_fill(~mask, -torch.inf), dim=1)
        numerator = scores[torch.arange(stop - start), positives]
        return (denominator - numerator).sum() / count

    loss = z.new_zeros(())
    for start in range(0, count, row_chunk):
        stop = min(start + row_chunk, count)
        # Bind loop values: checkpoint recomputation must use the same row range.
        fn = lambda value, a=start, b=stop: block(value, a, b)
        loss = loss + (checkpoint(fn, z, use_reentrant=False)
                       if torch.is_grad_enabled() and z.requires_grad else fn(z))
    return loss


class _WindowsBase(nn.Module):
    """Only replace logging/decoder construction and the CTC device dispatch."""

    def __init__(self, cfg: Any, codec: Any) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_chars = len(codec.chars)
        self.lr = cfg.learning_rate
        self.weight_decay = cfg.weight_decay

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _init_ctc_decoder(self) -> None:
        # Construct the same external lexical decoder once in the evaluator.
        pass

    def ctc_loss(self, pred: list[torch.Tensor], target: list[torch.Tensor],
                 pred_len: list[int], target_len: list[int]) -> torch.Tensor:
        for p, t, length in zip(pred, target, pred_len):
            needed = len(t) + int((t[1:] == t[:-1]).sum())
            if needed > length or length > len(p):
                raise ValueError("Impossible CTC target; never silently zero its loss")
        values = nn.utils.rnn.pad_sequence(pred).float().cpu()
        targets = nn.utils.rnn.pad_sequence(target, batch_first=True).cpu()
        return F.ctc_loss(values, targets, pred_len, target_len,
                          blank=self.n_chars, zero_infinity=True).to(self.device)


@lru_cache(maxsize=2)
def original_definitions(chunked: bool = True) -> dict[str, Any]:
    """Compile trusted local definitions without importing unrelated CUDA/SSM stacks."""
    ns = dict(torch=torch, np=np, nn=nn, F=F, random=random, logging=logging,
              os=os, List=List, Tuple=Tuple, Union=Union, Any=Any, dataclass=dataclass, field=field,
              jit=jit, torchmetrics=torchmetrics, defaultdict=defaultdict,
              GaddyBase=_WindowsBase, TextTransform=Any,
              PassThroughProfiler=PassThroughProfiler)
    compile_definitions(REPO / "data_utils.py", {"combine_fixed_length", "decollate_tensor"}, ns)
    compile_definitions(REPO / "dataloaders.py", {
        "collate_gaddy_or_speech", "split_batch_into_emg_neural_audio",
        "seeded_shuffle", "seeded_random_choice", "add_class_to_bin",
        "add_class_to_any_bin", "fill_remaining_bins", "pack_items"}, ns)
    compile_definitions(REPO / "align.py", {"time_warp", "align_from_distances"}, ns)
    compile_definitions(REPO / "contrastive.py", {
        "infoNCE_masks", "supNCE_mask", "nobatch_cross_contrastive_loss",
        "supervised_contrastive_loss"}, ns)
    if chunked:
        ns["nobatch_cross_contrastive_loss"] = exact_chunked_crosscon
    ns["TransformerEncoderLayer"] = TransformerEncoderLayer
    compile_definitions(REPO / "architecture.py", {"XtoTextConfig", "MONAConfig", "ResBlock", "MONA"}, ns)
    return ns


def build_original_model(recipe: dict, steps_per_epoch: int = 1,
                         model_overrides: dict | None = None,
                         checkpoint_transformer: bool = True) -> nn.Module:
    ns = original_definitions()
    values = dict(recipe["model"])
    values.update(model_overrides or {})
    cfg = ns["MONAConfig"](steps_per_epoch=steps_per_epoch, lm_directory=str(REPO),
        num_outs=41, togglePhones=True, seqlen=recipe["seqlen"], fixed_length=True,
        learning_rate=recipe["learning_rate"], weight_decay=recipe["weight_decay"],
        warmup_steps=recipe["warmup_steps"], gradient_accumulation_steps=recipe["gradient_accumulation"],
        num_train_epochs=recipe["total_epochs"], audio_lambda=1.0, emg_lambda=1.0,
        use_crossCon=True, use_supTcon=False, use_dtw=True,
        white_noise_sd=0, constant_offset_sd=0, latent_affine=True, **values)
    model = ns["MONA"](cfg, text_transform(), no_neural=True)

    def decoder(x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(0, 1)
        if model.training and checkpoint_transformer:
            for layer in model.transformer.layers:
                x = checkpoint(layer, x, use_reentrant=False, preserve_rng_state=True)
            if model.transformer.norm is not None:
                x = model.transformer.norm(x)
        else:
            x = model.transformer(x)
        return F.log_softmax(model.w_out(x.transpose(0, 1)), 2)

    model.decoder = decoder
    return model


def paper_lr_multiplier(step: int, warmup: int, updates_per_epoch: int) -> float:
    if step < warmup:
        return step / max(warmup, 1)
    return 0.5 ** sum(step >= epoch * updates_per_epoch for epoch in (125, 150, 175))


def source_hashes() -> dict[str, str]:
    from audit_training_data import sha256
    names = ["architecture.py", "dataloaders.py", "data_utils.py", "contrastive.py",
             "align.py", "transformer.py", "source_components.py", "prepared_data.py",
             "safe_assets.py", "kenlm_adapter.py", "mona_runtime/paper_recipe.py",
             "mona_runtime/paper_data.py", "scripts/run_paper_reproduction.py",
             "notebooks/tyler/2024-01-15_icml_models.py", "notebooks/tyler/batch_model_sweep.sh"]
    return {name: sha256(REPO / name) for name in names}
