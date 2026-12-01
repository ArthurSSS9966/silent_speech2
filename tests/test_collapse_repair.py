"""Opt-in pre-normalization must not change legacy checkpoint semantics."""

from copy import deepcopy
import sys
from pathlib import Path
import unittest
import tempfile
from unittest.mock import patch

import torch
from torch import nn
import pytorch_lightning as pl
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mona_cpu import MONACPU, ChannelLayerNorm, channel_normalizer
from mona_runtime.training import TrainingNetwork, TrainingDataset
from mona_runtime.training import MONATrainingModule
from mona_runtime.training import collate_examples, is_full_training_cohort, learning_rate_multiplier
from train_fullwidth_probe import gate
from scripts.verify_fullcohort_stability import stability_gates
from scripts.diagnose_fullcohort import select_indices
from transformer import TransformerEncoderLayer


class CollapseRepairTests(unittest.TestCase):
    def test_diagnostic_selection_visits_every_session_before_repeating(self):
        class Dataset:
            rows = [{"session": f"s{session:02}", "text_int": [1] * length}
                    for session in range(14) for length in (2, 20, 40, 80, 120, 150)]

            def __len__(self):
                return len(self.rows)

        dataset = Dataset()
        indices = select_indices(dataset, 32, 42)
        self.assertEqual(len(set(indices)), 32)
        self.assertEqual(len({dataset.rows[i]["session"] for i in indices[:14]}), 14)
        self.assertEqual(indices, select_indices(dataset, 32, 42))
        for count in (0, 100):
            with self.assertRaises(ValueError):
                select_indices(dataset, count, 42)

    def test_full_cohort_gate_requires_late_stability_not_best_epoch(self):
        protocol = dict(recent_validations=4, validation_epochs=12, minimum_optimizer_steps=20736,
                        previous_failure_step=18144, maximum_recent_dev_per=.9,
                        maximum_recent_empty_fraction=.05, maximum_recent_per_regression=.1)
        history = [{"epoch": epoch, "step": (epoch + 1) * 2592 - 1,
                    "val_per": .8, "val_empty_fraction": 0} for epoch in range(12)]
        self.assertTrue(all(stability_gates(history, protocol).values()))
        self.assertFalse(all(stability_gates(history[:7], protocol).values()))
        history[-1]["val_per"] = 1
        history[-1]["val_empty_fraction"] = 1
        self.assertFalse(all(stability_gates(history, protocol).values()))
        self.assertFalse(all(stability_gates([], protocol).values()))

    def test_update_based_decay_is_budget_independent_and_legacy_default_unchanged(self):
        for step in (0, 1, 999, 1000, 18144):
            self.assertEqual(learning_rate_multiplier(step, 1000), min(1, (step + 1) / 1000))
        self.assertEqual(learning_rate_multiplier(999, 1000, "inverse_sqrt"), 1)
        self.assertEqual(learning_rate_multiplier(3999, 1000, "inverse_sqrt"), .5)
        self.assertLess(learning_rate_multiplier(18143, 1000, "inverse_sqrt"), .24)
        with self.assertRaises(ValueError):
            learning_rate_multiplier(1, 1000, "bad")

    def test_explicit_id_pilot_is_never_labelled_full_training(self):
        self.assertTrue(is_full_training_cohort({"train_limit": 0}))
        self.assertFalse(is_full_training_cohort({"train_limit": 128}))
        self.assertFalse(is_full_training_cohort({"train_limit": 0, "train_ids": ["train/a"]}))

    def test_prenorm_residual_equation_and_mask(self):
        layer = TransformerEncoderLayer(16, 4, 32, dropout=0, norm_first=True).eval()
        x = torch.randn(7, 2, 16)
        mask = torch.tensor([[False] * 7, [False] * 4 + [True] * 3])
        with torch.no_grad():
            intermediate = x + layer.self_attn(layer.norm1(x), key_padding_mask=mask)
            expected = intermediate + layer.linear2(layer.activation(layer.linear1(layer.norm2(intermediate))))
            actual = layer(x, src_key_padding_mask=mask)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_legacy_default_has_same_state_and_predictions(self):
        config = dict(input_channels=8, d_model=16, num_heads=4, d_inner=32,
                      attn_layers=2, num_outs=41, latent_affine=True,
                      relative_positional_distance=100)
        original = MONACPU(config).eval()
        explicit = MONACPU({**config, "norm_first": False}).eval()
        explicit.load_state_dict(original.state_dict(), strict=True)
        self.assertIsNone(original.transformer.norm)
        x = torch.randn(2, 128, 8)
        with torch.no_grad():
            torch.testing.assert_close(original(x), explicit(x), rtol=0, atol=0)

    def test_prenorm_training_and_serving_strict_parity(self):
        config = dict(input_channels=8, d_model=16, num_heads=4, d_inner=32,
                      attn_layers=2, num_outs=41, latent_affine=True,
                      relative_positional_distance=100, norm_first=True)
        network = TrainingNetwork(config).eval()
        restored = MONACPU(deepcopy(config)).eval()
        restored.load_state_dict(network.state_dict(), strict=True)
        self.assertIsInstance(restored.transformer.norm, nn.LayerNorm)
        raw = torch.randn(2, 128, 8)
        lengths = torch.tensor([128, 80])
        with torch.no_grad():
            _, expected = network.branch(raw, lengths)
            torch.testing.assert_close(restored(raw, lengths), expected, rtol=0, atol=0)

    def test_overfit_gate_rejects_empty_or_constant_predictions(self):
        self.assertTrue(gate({"per": .04, "nonempty": 8, "unique_predictions": 8}, 8))
        for result in ({"per": .06, "nonempty": 8, "unique_predictions": 8},
                       {"per": .04, "nonempty": 7, "unique_predictions": 8},
                       {"per": .04, "nonempty": 8, "unique_predictions": 1}):
            self.assertFalse(gate(result, 8))

    def test_collapse_guard_grace_reset_and_disabled_default(self):
        module = object.__new__(MONATrainingModule)
        object.__setattr__(module, "config", {"collapse_guard": {"start_epoch": 3, "patience": 2}})
        object.__setattr__(module, "collapse_streak", 0)
        module.update_collapse_guard(8, 8, 0)
        self.assertEqual(module.collapse_streak, 0)
        module.update_collapse_guard(8, 8, 2)
        self.assertEqual(module.collapse_streak, 1)
        module.update_collapse_guard(7, 8, 3)
        self.assertEqual(module.collapse_streak, 0)
        module.update_collapse_guard(8, 8, 4)
        with self.assertRaisesRegex(RuntimeError, "CTC collapse guard"):
            module.update_collapse_guard(8, 8, 5)
        module.config = {}
        module.update_collapse_guard(8, 8, 6)

    def test_collapse_guard_waits_for_step_warmup_even_on_small_cohorts(self):
        module = object.__new__(MONATrainingModule)
        object.__setattr__(module, "config", {"warmup_steps": 1000,
                           "collapse_guard": {"start_epoch": 3, "patience": 2}})
        object.__setattr__(module, "collapse_streak", 0)
        for epoch in range(3, 16):
            module.update_collapse_guard(32, 32, epoch, (epoch + 1) * 32)
        self.assertEqual(module.collapse_streak, 0)
        module.update_collapse_guard(32, 32, 16, 1024)
        with self.assertRaisesRegex(RuntimeError, "CTC collapse guard"):
            module.update_collapse_guard(32, 32, 17, 1088)

    def test_channel_norm_is_padding_and_batch_independent(self):
        norm = ChannelLayerNorm(16)
        x = torch.randn(1, 16, 32)
        padded = torch.nn.functional.pad(x, (0, 100))
        torch.testing.assert_close(norm(x), norm(padded)[:, :, :32], rtol=0, atol=0)
        other = torch.randn_like(x) * 100
        torch.testing.assert_close(norm(x), norm(torch.cat([x, other]))[:1], rtol=0, atol=0)
        norm.eval()
        expected = norm(x)
        norm.train()
        torch.testing.assert_close(norm(x), expected, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            channel_normalizer(16, "unknown")

    def test_layer_frontend_prenorm_strict_roundtrip(self):
        config = dict(input_channels=8, d_model=16, num_heads=4, d_inner=32,
                      attn_layers=2, num_outs=41, latent_affine=True,
                      relative_positional_distance=100, norm_first=True, frontend_norm="layer")
        training = TrainingNetwork(config).eval()
        serving = MONACPU(config).eval()
        serving.load_state_dict(training.state_dict(), strict=True)
        self.assertFalse(any(isinstance(layer, nn.BatchNorm1d) for layer in training.modules()))
        x = torch.randn(2, 128, 8)
        lengths = torch.tensor([128, 72])
        with torch.no_grad():
            _, expected = training.branch(x, lengths)
            torch.testing.assert_close(serving(x, lengths), expected, rtol=0, atol=0)

    def test_explicit_cohort_rejects_other_partitions_duplicates_and_long_data(self):
        def fake_prepared(dataset, _path, _role):
            dataset.rows = [{"id": name, "shape": [length, 8], "paired_voiced": None,
                             "text_int": [1, 2]} for name, length in (
                                 ("train/a", 100), ("train/b", 120), ("train/long", 20000))]
        with patch("mona_runtime.training.PreparedEMGDataset.__init__", fake_prepared):
            result = TrainingDataset(Path("."), "train", {"window_samples": 8192, "train_ids": ["train/b"]})
            self.assertEqual([r["id"] for r in result.rows], ["train/b"])
            for ids in ([], ["train/a", "train/a"], ["dev/a"], ["train/long"]):
                with self.assertRaises(ValueError):
                    TrainingDataset(Path("."), "train", {"window_samples": 8192, "train_ids": ids})

    def test_guard_preserves_valid_checkpoint_before_aborting(self):
        config = dict(model=dict(input_channels=8, d_model=16, num_heads=4, d_inner=32,
                                 attn_layers=2, num_outs=41, latent_affine=True,
                                 relative_positional_distance=100, norm_first=True, frontend_norm="layer"),
                      dropout=0, window_samples=64, learning_rate=1e-10, weight_decay=0,
                      warmup_steps=0, loss_weights=dict(emg_ctc=1, audio_ctc=0, crossCon=0, supTcon=0),
                      collapse_guard=dict(start_epoch=1, patience=1))
        module = MONATrainingModule(config, [str(i) for i in range(40)] + ["_"], "test-data")
        with torch.no_grad():
            module.network.w_out.weight.zero_()
            module.network.w_out.bias.zero_()
            module.network.w_out.bias[-1] = 15
        sample = {"raw_emg": torch.randn(64, 8), "text_int": torch.tensor([1, 2]), "id": "train/test"}
        loader = DataLoader([sample], batch_size=1, collate_fn=collate_examples)
        with tempfile.TemporaryDirectory() as temp:
            trainer = pl.Trainer(max_epochs=1, accelerator="cpu", devices=1, logger=False,
                                 enable_checkpointing=False, enable_progress_bar=False,
                                 enable_model_summary=False, num_sanity_val_steps=0, default_root_dir=temp)
            with self.assertRaisesRegex(RuntimeError, "CTC collapse guard"):
                trainer.fit(module, loader, loader)
            saved = torch.load(Path(temp) / "collapse-epoch-000.ckpt", map_location="cpu", weights_only=True)
            self.assertEqual(saved["global_step"], 1)
            self.assertEqual(saved["collapse_streak"], 1)
            self.assertTrue(saved["optimizer_states"])
            self.assertTrue((Path(temp) / "collapse.json").is_file())


if __name__ == "__main__":
    unittest.main()
