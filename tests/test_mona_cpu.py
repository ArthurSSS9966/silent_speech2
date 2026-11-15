"""Numerical checks against selected current training-source definitions."""

import ast
import contextlib
import io
import json
import logging
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import librosa
import numpy as np
import scipy
import torch
from torch import nn
import torch.nn.functional as F
import torchaudio

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from mona_cpu import MONACPU, ResBlock, prepare_emg
from transformer import TransformerEncoderLayer


def source_nodes(name: str, wanted: set[str]) -> list[ast.AST]:
    return [node for node in ast.parse((REPO / name).read_text(encoding='utf-8')).body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted]


def compile_nodes(nodes: list[ast.AST], namespace: dict) -> None:
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<selected-training-source>', 'exec'), namespace)


class SourceParityTests(unittest.TestCase):
    def test_model_constructor_and_forward_match_source(self):
        class Base(nn.Module):
            def __init__(self, cfg, text_transform):
                super().__init__()

            def _init_ctc_decoder(self):
                pass

        nodes = source_nodes('architecture.py', {'ResBlock', 'MONA'})
        mona = next(node for node in nodes if node.name == 'MONA')
        mona.body = [node for node in mona.body if isinstance(node, ast.FunctionDef)
                     and node.name in {'__init__', 'emg_encoder', 'decoder'}]
        attributes = {node.attr for node in ast.walk(mona) if isinstance(node, ast.Attribute)
                      and isinstance(node.value, ast.Name) and node.value.id == 'cfg'}
        config = dict(input_channels=8, d_model=32, num_heads=4, d_inner=64,
                      attn_layers=2, num_outs=41, latent_affine=True,
                      relative_positional_distance=100)
        cfg = {name: 1 for name in attributes}
        cfg.update(config, beta=2 ** -0.5, dropout=0.2, togglePhones=True, lm_directory='.')
        namespace = {'nn': nn, 'F': F, 'GaddyBase': Base, 'MONAConfig': SimpleNamespace,
                     'TextTransform': SimpleNamespace, 'List': list,
                     'PassThroughProfiler': object, 'TransformerEncoderLayer': TransformerEncoderLayer,
                     'logging': logging, 'os': os}
        compile_nodes(nodes, namespace)
        original = namespace['MONA'](SimpleNamespace(**cfg), SimpleNamespace(chars=list(range(40))),
                                     no_neural=True).eval()
        candidate = MONACPU(config).eval()
        candidate.load_state_dict(original.state_dict(), strict=True)
        x = torch.randn(1, 192, 8)
        with torch.inference_mode(), contextlib.redirect_stdout(io.StringIO()):
            expected = original.decoder(original.emg_encoder(x))
            actual = candidate(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_resblock_aliases_match_source(self):
        namespace = {'nn': nn}
        compile_nodes(source_nodes('architecture.py', {'ResBlock'}), namespace)
        original = namespace['ResBlock'](8, 32, 2, beta=0.5).eval()
        candidate = ResBlock(8, 32, 2, beta=0.5).eval()
        candidate.load_state_dict(original.state_dict(), strict=True)
        with torch.inference_mode():
            x = torch.randn(1, 8, 96)
            torch.testing.assert_close(candidate(x), original(x), rtol=0, atol=0)

    def test_real_raw_preprocessing_matches_source(self):
        sample = REPO.parent / 'Dataset/emg_data/silent_parallel_data/5-10_silent/100_emg.npy'
        if not sample.exists():
            self.skipTest('Local paired dataset required')
        namespace = {'np': np, 'scipy': scipy, 'librosa': librosa, 'torch': torch,
                     'torchaudio': torchaudio, 'os': os, 'json': json,
                     'mel_basis': {}, 'hann_window': {}, 'REMOVE_CHANNELS': [],
                     'phoneme_inventory': ['sil']}
        compile_nodes(source_nodes('data_utils.py', {
            'normalize_volume', 'dynamic_range_compression_torch', 'spectral_normalize_torch',
            'mel_spectrogram', 'load_audio', 'double_average', 'get_emg_features'}), namespace)
        compile_nodes(source_nodes('read_emg.py', {
            'remove_drift', 'notch', 'notch_harmonics', 'subsample', 'apply_to_all',
            'load_utterance'}), namespace)
        raw = namespace['load_utterance'](str(sample.parent), 100)[-1]
        expected = 50 * np.tanh((raw / 20) / 50.0)
        actual, info = prepare_emg(sample)
        self.assertEqual(info['frames'], 240)
        np.testing.assert_array_equal(actual, expected)


if __name__ == '__main__':
    unittest.main()
