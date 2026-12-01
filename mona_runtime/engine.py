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
from mona_runtime.stream import CausalPreprocessor, PacketCursor, TextCommitter
from mona_runtime.input_contract import InputContract
from mona_runtime.frontend import BufferedFrontendConfig, BufferedOfflinePreprocessor


def frontend_config(bundle: dict) -> BufferedFrontendConfig | None:
    """Separate the raw-input adapter from the checkpoint's training preprocessing."""
    incoming = bundle.get("input_preprocessing", bundle["preprocessing"])
    if incoming in {"buffered-offline-v1", "buffered-short-v1", "buffered-extrapolated-v1"}:
        if bundle["preprocessing"] != "prepared-v1":
            raise ValueError("Buffered offline adapter requires an offline-trained checkpoint")
        saved = bundle.get("frontend", {})
        kind = BufferedFrontendConfig
        if incoming == "buffered-short-v1":
            from mona_runtime.low_latency import ShortBufferConfig
            kind = ShortBufferConfig
        elif incoming == "buffered-extrapolated-v1":
            from mona_runtime.predictive_frontend import PredictiveConfig
            kind = PredictiveConfig
        config = kind(**{key: saved[key] for key in (
            "core_samples", "left_samples", "right_samples", "initial_crop")})
        if saved != config.to_dict():
            raise ValueError("Buffered frontend metadata does not match its implementation")
        return config
    if incoming != bundle["preprocessing"]:
        raise ValueError("Unsupported checkpoint/input frontend combination")
    return None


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
    if frontend_config(bundle) is not None:
        if bundle.get("frontend_source_sha256") != sha256(Path(__file__).with_name("frontend.py")):
            raise ValueError("Buffered frontend implementation differs from the packaged adapter")
    if bundle.get("input_preprocessing") in {"buffered-short-v1", "buffered-extrapolated-v1"} or "inference_policy" in bundle:
        from mona_runtime.latency_runtime import verify_policy
        verify_policy(bundle)
    return bundle


class InferenceEngine:
    def __init__(self, path: Path, device: str = "cpu") -> None:
        self.bundle_path = path.resolve()
        self.bundle = read_bundle(path)
        self.identity = sha256(path)
        if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
            raise ValueError("Requested inference device unavailable")
        self.device = torch.device(device)
        self.policy = self.bundle.get("inference_policy")
        if self.policy and (device != "cuda" or not torch.cuda.is_bf16_supported()):
            raise ValueError("The measured low-latency policy requires BF16-capable CUDA; no implicit CPU fallback")
        if self.policy:
            torch.set_float32_matmul_precision("high")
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
        decoder_args = (
            Path(self.bundle["assets"]["lexicon"]["resolved"]),
            Path(self.bundle["assets"]["language_model"]["resolved"]), self.tokens,
            Path(module_dir) if module_dir else None)
        if self.policy:
            from mona_runtime.latency_runtime import make_native_pair
            self.decoder, self.partial_decoder, self.lm = make_native_pair(*decoder_args, self.bundle["beam_size"])
        else:
            self.decoder, self.lm = make_decoder(*decoder_args, "lower", self.bundle.get("beam_size", 50))
        self.lock = threading.Lock()
        self.window = self.bundle["window_samples"]
        self.minimum_confidence = self.bundle.get("minimum_confidence", 0.0)
        self.warmup_seconds = 0.0
        if self.policy:
            from mona_runtime.low_latency import acoustic
            before = time.perf_counter()
            for length in (256, 1024, 4096, self.window):
                values, _ = acoustic(self.model, np.zeros((length, 8), np.float32))
            self.decoder(torch.from_numpy(values)[None].contiguous())
            self.warmup_seconds = time.perf_counter() - before

    def decode(self, x: np.ndarray, final: bool = True) -> dict:
        if not 8 <= len(x) <= self.window or x.shape[1] != 8 or not np.isfinite(x).all():
            raise ValueError("Inference window invalid")
        started = time.perf_counter()
        with self.lock, torch.inference_mode():
            acquired = time.perf_counter()
            if self.policy:
                from mona_runtime.low_latency import acoustic
                values, _ = acoustic(self.model, x)
                emissions = torch.from_numpy(values)[None].contiguous()
            else:
                tensor = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(self.device)
                padded = F.pad(tensor, (0, 0, 0, self.window - len(tensor)))
                emissions = self.model(padded[None], torch.tensor([len(tensor)], device=self.device))
                emissions = emissions[:, :len(tensor) // 8].cpu().contiguous()
            model_done = time.perf_counter()
            decoder = self.partial_decoder if self.policy and not final else self.decoder
            hypotheses = decoder(emissions)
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
        config = frontend_config(self.bundle)
        return {"schema": 1, "software_ready": True, "live_ready": self.bundle["live_qualified"],
                "model_identity": self.identity, "qualification": self.bundle["qualification"],
                "preprocessing": self.bundle["preprocessing"], "device": str(self.device),
                "window_samples": self.window, "window_seconds": self.window / 689.06,
                "input_preprocessing": self.bundle.get("input_preprocessing", self.bundle["preprocessing"]),
                "frontend": config.to_dict() if config else None,
                "inference_policy": self.policy, "startup_warmup_seconds": self.warmup_seconds,
                "lookahead": ("Delayed raw-EMG cores; full received phrase window is recomputed"
                              if config else "No future packets; full received phrase window is recomputed"),
                "endpointing": "manual or maximum phrase length; automatic thresholds uncalibrated"}


class StreamSession:
    def __init__(self, engine: InferenceEngine, contract: InputContract,
                 session_id: str | None = None, hop_samples: int | None = None) -> None:
        if contract.mode == "live":
            if not engine.bundle.get("live_qualified"):
                raise ValueError("No real-device-qualified model is packaged; live mode remains blocked")
            expected = engine.bundle["live_evidence"]["input_contract"]
            for key in ("channels", "sample_rate", "units", "scale_to_training", "preprocessing"):
                if json.dumps(contract.to_dict()[key]) != json.dumps(expected[key]):
                    raise ValueError(f"Live device differs from qualification: {key}")
        config = frontend_config(engine.bundle)
        if contract.preprocessing != engine.bundle.get("input_preprocessing", engine.bundle["preprocessing"]):
            raise ValueError("Model and input preprocessing differ; retrain/export a matching model")
        self.engine = engine
        self.contract = contract
        self.cursor = PacketCursor(contract)
        self.preprocessor = (BufferedOfflinePreprocessor(contract.sample_rate, config) if config
                             else CausalPreprocessor(contract.sample_rate))
        if contract.preprocessing == "buffered-extrapolated-v1":
            from mona_runtime.predictive_frontend import PredictivePreprocessor
            self.preprocessor = PredictivePreprocessor(contract.sample_rate, config)
        self.committer = TextCommitter(session_id or uuid.uuid4().hex)
        self.buffer = np.empty((0, 8), dtype=np.float32)
        hop_samples = hop_samples if hop_samples is not None else engine.bundle.get("hop_samples", 176)
        if not 8 <= hop_samples <= engine.window or hop_samples % 8:
            raise ValueError("Hop must be a positive multiple of eight within the model window")
        self.hop = hop_samples
        self.last_decode = 0
        self.last_activity = time.monotonic()
        self.signal_quality = {"status": "no_samples"}
        self.last_preprocessing_seconds = 0.0
        self.state_lock = threading.RLock()
        self.frontend_config = config

    def _event(self, final: bool = False, reason: str = "manual") -> dict:
        if len(self.buffer) >= 8:
            decoded = (self.engine.decode(self.buffer, final=final) if self.engine.bundle.get("inference_policy")
                       else self.engine.decode(self.buffer))
        else:
            decoded = {"text": "", "confidence": 0.0, "phone_ids": [], "processing_seconds": 0.0}
        event = self.committer.update(decoded.pop("text"), final, reason)
        event.update(decoded, mode=self.contract.mode, model_identity=self.engine.identity,
                     input_samples=self.cursor.sample, buffered_samples=len(self.buffer),
                     server_event_ns=time.monotonic_ns())
        if self.frontend_config:
            event["frontend_maximum_delay_seconds"] = self.frontend_config.maximum_delay_seconds
            event["frontend_strictly_causal"] = False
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
        if self.contract.preprocessing == "causal-v1" or self.frontend_config:
            x = self.preprocessor.process(x)
        else:
            x = x.astype(np.float32)
        self.last_preprocessing_seconds = time.perf_counter() - started
        return self._append_processed(x)

    def _append_processed(self, x: np.ndarray) -> list[dict]:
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
            if self.frontend_config:
                raise ValueError("Use finalize_events to retain all delayed endpoint outputs")
            return self._event(True)

    def finalize_events(self) -> list[dict]:
        """Flush delayed samples without losing any maximum-window final events."""
        with self.state_lock:
            events = []
            self.last_preprocessing_seconds = 0.0
            if self.frontend_config:
                started = time.perf_counter()
                tail = (self.preprocessor.flush() if self.preprocessor.input_count >= 13
                        else np.empty((0, 8), dtype=np.float32))
                self.preprocessor.reset()
                self.last_preprocessing_seconds = time.perf_counter() - started
                events.extend(self._append_processed(tail))
            # A window-limit event can consume the tail exactly; do not emit a
            # second empty final for the same explicit endpoint.
            if len(self.buffer) or not events:
                events.append(self._event(True))
            return events

    def reset(self) -> None:
        with self.state_lock:
            self._reset()

    def _reset(self) -> None:
        self.cursor = PacketCursor(self.contract)
        self.preprocessor.reset()
        self.buffer = np.empty((0, 8), dtype=np.float32)
        self.last_decode = 0
        self.committer = TextCommitter(uuid.uuid4().hex)
