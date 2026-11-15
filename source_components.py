"""Load selected trusted repository definitions, not legacy serialized classes."""

import ast
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import string
from typing import Any

import librosa
import numpy as np
import scipy.signal
import torch
import torchaudio

REPO = Path(__file__).resolve().parent


def compile_definitions(path: Path, names: set[str], namespace: dict[str, Any]) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
             and n.name in names]
    if {n.name for n in nodes} != names:
        raise ValueError(f"Trusted source definitions changed: {path}")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)


@lru_cache(maxsize=1)
def signal_components() -> dict[str, Any]:
    from textgrids import TextGrid

    tree = ast.parse((REPO / "data_utils.py").read_text(encoding="utf-8"))
    inventory = next(ast.literal_eval(n.value) for n in tree.body
                     if isinstance(n, ast.Assign) and any(
                         isinstance(t, ast.Name) and t.id == "phoneme_inventory" for t in n.targets))
    ns = {"np": np, "librosa": librosa, "scipy": scipy, "torch": torch,
          "torchaudio": torchaudio, "os": os, "json": json, "string": string,
          "TextGrid": TextGrid, "phoneme_inventory": inventory,
          "REMOVE_CHANNELS": [], "mel_basis": {}, "hann_window": {}}
    compile_definitions(REPO / "data_utils.py", {
        "normalize_volume", "dynamic_range_compression_torch", "spectral_normalize_torch",
        "mel_spectrogram", "load_audio", "double_average", "get_emg_features",
        "read_phonemes", "FeatureNormalizer"}, ns)
    compile_definitions(REPO / "read_emg.py", {
        "remove_drift", "notch", "notch_harmonics", "subsample", "apply_to_all",
        "load_utterance"}, ns)
    return ns


@lru_cache(maxsize=1)
def text_transform() -> Any:
    resource_dir = REPO / ".cache/nltk_data"
    os.environ["NLTK_DATA"] = str(resource_dir)
    import nltk
    import jiwer
    from unidecode import unidecode

    nltk.data.path.insert(0, str(resource_dir))
    for name in ("corpora/cmudict", "taggers/averaged_perceptron_tagger",
                 "taggers/averaged_perceptron_tagger_eng"):
        nltk.data.find(name)
    from g2p_en import G2p

    ns = {"jiwer": jiwer, "unidecode": unidecode, "G2p": G2p, "re": re, "string": string}
    compile_definitions(REPO / "data_utils.py", {
        "numToWords", "convertNumbersToStrings", "applyCustomCorrections", "TextTransform"}, ns)
    return ns["TextTransform"](togglePhones=True)
