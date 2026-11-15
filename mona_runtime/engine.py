"""Bounded phrase-window inference with explicit diagnostic/live qualification."""

import json
from pathlib import Path
import threading
import time
from typing import Any
import uuid

import numpy as np
import torch
from torch.nn import functional as F

from mona_runtime.assets import sha256
from kenlm_adapter import make_decoder
from mona_cpu import MONACPU
from mona_runtime.stream import CausalPreprocessor, InputContract, PacketCursor, TextCommitter


def read_bundle(path: Path) -> dict:
    path = path.resolve()
    bundle = json.loads(path.read_text(encoding="utf-8"))
    if bundle.get("schema") != 1 or type(bundle.get("live_qualified")) is not bool:
        raise ValueError("Invalid release qualification schema")
    if bundle["live_qualified"]:
        from mona_runtime.qualification import verify_live_evidence
        verify_live_evidence(bundle, path.parent)
    for name in ("checkpoint", "lexicon", "language_model"):
        asset = bundle["assets"][name]
        target = Path(asset["path"])
        if not target.is_absolute():
            target = path.parent / target
        if not target.is_file() or sha256(target) != asset["sha256"]:
            raise ValueError(f"Missing or changed release asset: {name}")
        asset["resolved"] = str(target)
    if type(bundle["window_samples"]) is not int or not 64 <= bundle["window_samples"] <= 16384 or bundle["window_samples"] % 8:
        raise ValueError("Model window outside bounded service limits")
    return bundle


class InferenceEngine:
    def __init__(self, path: Path, device: str = "cpu") -> None:
        self.bundle_path = path.resolve()
        self.bundle = read_bundle(path)
        self.identity = sha256(path)
        if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
            raise ValueError("Requested inference device unavailable")
        self.device = torch.device(device)
        checkpoint = torch.load(self.bundle["assets"]["checkpoint"]["resolved"],
                                map_location="cpu", weights_only=True)
        if checkpoint.get("preprocessing", "prepared-v1") != self.bundle["preprocessing"]:
            raise ValueError("Checkpoint and release preprocessing differ")
        self.tokens = checkpoint["tokens"]
        if self.tokens != self.bundle["tokens"] or self.tokens[-1] != "_":
            raise ValueError("Checkpoint/release vocabulary mismatch")
        self.model = MONACPU(checkpoint["config"]).to(self.device).eval()
        self.model.load_state_dict(checkpoint["state_dict"], strict=True)
        module_dir = self.bundle.get("kenlm_module_dir")
        self.decoder, self.lm = make_decoder(
            Path(self.bundle["assets"]["lexicon"]["resolved"]),
            Path(self.bundle["assets"]["language_model"]["resolved"]), self.tokens,
            Path(module_dir) if module_dir else None, "lower", self.bundle.get("beam_size", 50))
        self.lock = threading.Lock()
        self.window = self.bundle["window_samples"]
        self.minimum_confidence = self.bundle.get("minimum_confidence", 0.0)

    def decode(self, x: np.ndarray) -> dict:
        if not 8 <= len(x) <= self.window or x.shape[1] != 8 or not np.isfinite(x).all():
            raise ValueError("Inference window invalid")
        started = time.perf_counter()
        with self.lock, torch.inference_mode():
            acquired = time.perf_counter()
            tensor = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(self.device)
            padded = F.pad(tensor, (0, 0, 0, self.window - len(tensor)))
            emissions = self.model(padded[None], torch.tensor([len(tensor)], device=self.device))
            emissions = emissions[:, :len(tensor) // 8].cpu().contiguous()
            model_done = time.perf_counter()
            hypotheses = self.decoder(emissions)
            beam_done = time.perf_counter()
            ids = emissions[0].argmax(-1)
            active = ids != len(self.tokens) - 1
            confidence = float(emissions[0].max(-1).values[active].exp().mean()) if active.any() else 0.0
            text = " ".join(hypotheses[0][0].words) if hypotheses[0] else ""
            if confidence < self.minimum_confidence or not active.any():
                text = ""
            phones = torch.unique_consecutive(ids).tolist()
        return {"text": text, "confidence": confidence, "confidence_kind": "uncalibrated_active_phone_mean",
                "phone_ids": [x for x in phones if x != len(self.tokens) - 1],
                "queue_wait_seconds": acquired - started, "model_seconds": model_done - acquired,
                "beam_seconds": beam_done - model_done,
                "processing_seconds": time.perf_counter() - started}

    def health(self) -> dict:
        return {"schema": 1, "software_ready": True, "live_ready": self.bundle["live_qualified"],
                "model_identity": self.identity, "qualification": self.bundle["qualification"],
                "preprocessing": self.bundle["preprocessing"], "device": str(self.device),
                "window_samples": self.window, "window_seconds": self.window / 689.06,
                "lookahead": "No future packets; full received phrase window is recomputed",
                "endpointing": "manual or maximum phrase length; automatic thresholds uncalibrated"}


class StreamSession:
    def __init__(self, engine: InferenceEngine, contract: InputContract,
                 session_id: str | None = None, hop_samples: int = 176) -> None:
        if contract.mode == "live":
            if not engine.bundle.get("live_qualified"):
                raise ValueError("No real-device-qualified model is packaged; live mode remains blocked")
            expected = engine.bundle["live_evidence"]["input_contract"]
            for key in ("channels", "sample_rate", "units", "scale_to_training", "preprocessing"):
                if json.dumps(contract.to_dict()[key]) != json.dumps(expected[key]):
                    raise ValueError(f"Live device differs from qualification: {key}")
        if contract.preprocessing != engine.bundle["preprocessing"]:
            raise ValueError("Model and input preprocessing differ; retrain/export a matching model")
        self.engine = engine
        self.contract = contract
        self.cursor = PacketCursor(contract)
        self.preprocessor = CausalPreprocessor(contract.sample_rate)
        self.committer = TextCommitter(session_id or uuid.uuid4().hex)
        self.buffer = np.empty((0, 8), dtype=np.float32)
        if not 8 <= hop_samples <= engine.window or hop_samples % 8:
            raise ValueError("Hop must be a positive multiple of eight within the model window")
        self.hop = hop_samples
        self.last_decode = 0
        self.last_activity = time.monotonic()
        self.signal_quality = {"status": "no_samples"}
        self.last_preprocessing_seconds = 0.0
        self.state_lock = threading.RLock()

    def _event(self, final: bool = False, reason: str = "manual") -> dict:
        decoded = self.engine.decode(self.buffer) if len(self.buffer) >= 8 else {
            "text": "", "confidence": 0.0, "phone_ids": [], "processing_seconds": 0.0}
        event = self.committer.update(decoded.pop("text"), final, reason)
        event.update(decoded, mode=self.contract.mode, model_identity=self.engine.identity,
                     input_samples=self.cursor.sample, buffered_samples=len(self.buffer),
                     server_event_ns=time.monotonic_ns())
        if final:
            self.buffer = np.empty((0, 8), dtype=np.float32)
            self.last_decode = 0
        else:
            self.last_decode = len(self.buffer)
        return event

    def feed(self, packet: dict) -> list[dict]:
        with self.state_lock:
            return self._feed(packet)

    def _feed(self, packet: dict) -> list[dict]:
        started = time.perf_counter()
        x = self.cursor.accept(packet)
        flat = np.flatnonzero(np.ptp(x, axis=0) == 0).tolist()
        self.signal_quality = {"status": "flat_channel_warning" if flat else "numeric_checks_passed",
                               "flat_channels": flat, "physical_quality_qualified": False}
        self.last_activity = time.monotonic()
        if self.contract.preprocessing == "causal-v1":
            x = self.preprocessor.process(x)
        else:
            x = x.astype(np.float32)
        self.last_preprocessing_seconds = time.perf_counter() - started
        events = []
        while len(x):
            available = self.engine.window - len(self.buffer)
            take = min(available, len(x), self.hop - (len(self.buffer) - self.last_decode))
            self.buffer = np.concatenate([self.buffer, x[:take]])
            x = x[take:]
            if len(self.buffer) == self.engine.window:
                events.append(self._event(True, "window_limit"))
            elif len(self.buffer) - self.last_decode >= self.hop:
                events.append(self._event())
        return events

    def finalize(self) -> dict:
        with self.state_lock:
            return self._event(True)

    def reset(self) -> None:
        with self.state_lock:
            self._reset()

    def _reset(self) -> None:
        self.cursor = PacketCursor(self.contract)
        self.preprocessor.reset()
        self.buffer = np.empty((0, 8), dtype=np.float32)
        self.last_decode = 0
        self.committer = TextCommitter(uuid.uuid4().hex)
