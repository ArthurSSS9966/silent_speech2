import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recover_mona_config import recover_dimensions, recover_training_state, source_phone_tokens


def fixture():
    shapes = {
        'emg_conv_blocks.0.conv1.weight': (768, 8, 3),
        'w_out.weight': (41, 768),
        'emg_latent_norm.weight': (768,),
    }
    for layer in range(6):
        prefix = f'transformer.layers.{layer}.'
        shapes[prefix + 'self_attn.w_q'] = (8, 768, 96)
        shapes[prefix + 'self_attn.relative_positional.embeddings'] = (8, 199, 96, 1)
        shapes[prefix + 'linear1.weight'] = (3072, 768)
    return {key: SimpleNamespace(shape=shape) for key, shape in shapes.items()}


class RecoverConfigTests(unittest.TestCase):
    def test_dimensions(self):
        result = recover_dimensions(fixture())
        self.assertEqual(result['num_heads'], 8)
        self.assertEqual(result['attn_layers'], 6)
        self.assertEqual(result['relative_positional_distance'], 100)
        self.assertTrue(result['latent_affine'])

    def test_inconsistent_layer_rejected(self):
        state = fixture()
        state['transformer.layers.2.self_attn.w_q'].shape = (3, 768, 256)
        with self.assertRaises(ValueError):
            recover_dimensions(state)

    def test_missing_layer_rejected(self):
        state = {key: value for key, value in fixture().items()
                 if not key.startswith('transformer.layers.2.')}
        with self.assertRaises(ValueError):
            recover_dimensions(state)

    def test_source_token_order(self):
        tokens = source_phone_tokens(Path(__file__).resolve().parents[1] / 'data_utils.py')
        self.assertEqual(len(tokens), 41)
        self.assertEqual(tokens[:3], ['AA', 'AE', 'AH'])
        self.assertEqual(tokens[-2:], ['|', '_'])
        self.assertEqual(len(set(tokens)), len(tokens))

    def test_saved_training_state_keeps_evidence_separate(self):
        checkpoint = {'epoch': 19, 'global_step': 4000,
                      'loops': {'fit_loop': {'epoch_loop.val_loop.batch_progress':
                                            {'current': {'completed': 20}}}},
                      'optimizer_states': [{'param_groups': [{'lr': 0.0003,
                                                              'weight_decay': 0.1,
                                                              'params': [0, 1]}]}]}
        with tempfile.TemporaryDirectory() as directory:
            metrics = Path(directory) / 'metrics.csv'
            metrics.write_text('epoch,val/wer,train/cross_contrastive_loss\n0,1.0,\n0,,0.0\n',
                               encoding='utf-8')
            result = recover_training_state(checkpoint, metrics)
        self.assertEqual(result['global_step'], 4000)
        self.assertEqual(result['completed_validation_batches_last_epoch'], 20)
        self.assertNotIn('params', result['optimizer_parameter_groups'][0])
        self.assertEqual(result['metrics']['summary']['val/wer']['last'], 1.0)
        self.assertEqual(result['metrics']['summary']['train/cross_contrastive_loss']['count'], 1)


if __name__ == '__main__':
    unittest.main()
