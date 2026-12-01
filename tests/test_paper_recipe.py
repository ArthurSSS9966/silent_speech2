"""Parity and safety tests for the opt-in original MONA training adapter."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mona_runtime.paper_recipe import (build_original_model, exact_chunked_crosscon,
                                      original_definitions, paper_lr_multiplier)
from mona_runtime.paper_data import SpeechWithoutSideEffects, tensor_bytes
from scripts.run_paper_reproduction import checkpoint_load, checkpoint_save, efficacy_gates, evaluate
from mona_runtime.error_analysis import summarize


class PaperRecipeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.recipe = json.loads(Path("configs/paper-reproduction-v1.json").read_text())

    def test_chunked_loss_and_gradient_match_original_source(self):
        original = original_definitions(False)["nobatch_cross_contrastive_loss"]
        for seed in range(5):
            torch.manual_seed(seed)
            x = torch.randn(7, 5, dtype=torch.float64, requires_grad=True)
            y = torch.randn_like(x, requires_grad=True)
            a = original(x, y)
            grad_a = torch.autograd.grad(a, (x, y))
            b = exact_chunked_crosscon(x, y, row_chunk=3)
            grad_b = torch.autograd.grad(b, (x, y))
            torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
            for p, q in zip(grad_a, grad_b):
                torch.testing.assert_close(p, q, atol=1e-10, rtol=1e-10)

    def test_original_forward_and_checkpointed_decoder_are_equal(self):
        tiny = dict(d_model=16, num_heads=2, attn_layers=2, d_inner=32)
        torch.manual_seed(17)
        model = build_original_model(self.recipe, model_overrides=tiny)
        x = torch.randn(2, 17, 16, requires_grad=True)
        original_decoder = original_definitions()["MONA"].decoder
        for train in (False, True):
            model.train(train)
            torch.manual_seed(31)
            with contextlib.redirect_stdout(io.StringIO()):
                expected = original_decoder(model, x)
            grad_a = torch.autograd.grad(expected.square().mean(), x)[0]
            torch.manual_seed(31)
            actual = model.decoder(x)
            grad_b = torch.autograd.grad(actual.square().mean(), x)[0]
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(grad_a, grad_b)
        self.assertIsInstance(model.emg_latent_norm, torch.nn.BatchNorm1d)
        self.assertIsNone(model.transformer.norm)

    def test_source_pairing_and_dtw_objective_backpropagate_all_branches(self):
        torch.manual_seed(3)
        model = build_original_model(self.recipe, model_overrides=dict(
            d_model=16, num_heads=2, attn_layers=1, d_inner=32))
        model.seqlen = 32
        def emg(silent):
            row = dict(raw_emg=torch.randn(256, 8), audio_features=torch.randn(32, 80),
                       text="test", text_int=torch.tensor([1, 2, 3]), phonemes=torch.zeros(32, dtype=torch.long),
                       silent=silent)
            if silent:
                row.update(parallel_voiced_raw_emg=torch.randn(256, 8),
                           parallel_voiced_audio_features=torch.randn(32, 80))
            return row
        speech = dict(audio_features=torch.randn(32, 80), text="test", text_int=torch.tensor([1, 2, 3]),
                      phonemes=torch.zeros(32, dtype=torch.long))
        batch = original_definitions()["collate_gaddy_or_speech"]([emg(True), emg(False), speech])
        outputs = model(batch)
        self.assertEqual(len(outputs["emg_pred"]), 3)  # parallel, silent, vocal
        self.assertEqual(len(outputs["audio_pred"]), 3)
        terms = model.calc_loss(**outputs)
        self.assertTrue(torch.isfinite(terms["loss"]))
        self.assertGreater(float(terms["cross_contrastive_loss"]), 0)
        terms["loss"].backward()
        for name in ("emg_latent_linear", "audio_latent_linear", "w_out"):
            self.assertGreater(float(getattr(model, name).weight.grad.abs().sum()), 0)

    def test_original_sampler_and_epoch_scheduler(self):
        ns = original_definitions()
        classes = np.array([0] * 20 + [1] * 60 + [2] * 200)
        lengths = np.array([10] * len(classes))
        a = ns["pack_items"](lengths, classes, 150, np.array([.112, .388, .5]), [0], seed=91)
        b = ns["pack_items"](lengths, classes, 150, np.array([.112, .388, .5]), [0], seed=91)
        self.assertEqual(a, b)
        self.assertTrue(all(0 in classes[batch] and lengths[batch].sum() <= 150 for batch in a))
        self.assertEqual(paper_lr_multiplier(0, 500, 100), 0)
        self.assertEqual(paper_lr_multiplier(500, 500, 100), 1)
        self.assertEqual(paper_lr_multiplier(12500, 500, 100), .5)
        self.assertEqual(paper_lr_multiplier(17500, 500, 100), .125)
        self.assertEqual(self.recipe["warmup_steps"], 1000 // self.recipe["gradient_accumulation"])

    def test_failed_or_incomplete_validation_cannot_authorize_full_training(self):
        good = dict(per=.4, wer=.4, empty=0, unique_predictions=105, utterances=105)
        baseline = dict(good, per=.5, wer=.5)
        interval = dict(candidate_minus_baseline_95_interval=[-.12, -.08])
        history = [dict(epoch=e, calibration=good) for e in (23, 25, 27, 29)]
        gates = efficacy_gates(self.recipe, baseline, baseline, baseline, baseline,
                              good, good, [interval], history, True, .2, 1.)
        self.assertTrue(all(gates.values()))
        gates = efficacy_gates(self.recipe, baseline, baseline, baseline, baseline,
                              good, good, [interval], history[:-1], True, .2, 1.)
        self.assertFalse(all(gates.values()))
        gates = efficacy_gates(self.recipe, baseline, baseline, baseline, baseline,
                              good, good, [interval], history, True)
        self.assertFalse(gates["training_probe_learned"])

    def test_cpu_checkpoint_preserves_parameters_optimizer_scheduler_and_rng(self):
        model = build_original_model(self.recipe, model_overrides=dict(
            d_model=16, num_heads=2, attn_layers=1, d_inner=32))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: (s + 1) / 10)
        model.w_out.weight.sum().backward()
        optimizer.step()
        scheduler.step()
        original = model.w_out.weight.detach().clone()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            checkpoint_save(path, model, optimizer, scheduler, 1, 1, dict(test=True))
            expected_rng = torch.rand(3)
            with torch.no_grad():
                model.w_out.weight.zero_()
            state = checkpoint_load(path, model, optimizer, scheduler, dict(test=True))
            torch.testing.assert_close(model.w_out.weight, original)
            torch.testing.assert_close(torch.rand(3), expected_rng)
            self.assertEqual(state["epoch"], 1)
            self.assertEqual(scheduler.last_epoch, 1)
            self.assertTrue(optimizer.state)

    def test_tensor_cache_accounting_is_bounded_and_speech_adapter_imports(self):
        self.assertEqual(tensor_bytes(dict(x=torch.ones(4, 8), id="x")), 128)
        self.assertTrue(callable(SpeechWithoutSideEffects._labels))

    def test_training_and_zero_input_probes_emit_countable_predictions(self):
        model = build_original_model(self.recipe, model_overrides=dict(
            d_model=16, num_heads=2, attn_layers=1, d_inner=32))
        dataset = [dict(id="train-only-test", raw_emg=torch.randn(128, 8),
                        text_int=torch.tensor([1, 2]), text="test")]
        for zero in (False, True):
            rows = evaluate(model, dataset, [0], None, None, include_words=False, zero_input=zero)
            self.assertEqual(summarize(rows)["utterances"], 1)
            self.assertIn("predicted", rows[0])


if __name__ == "__main__":
    unittest.main()
