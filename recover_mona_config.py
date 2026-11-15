"""Recover tensor-identifiable MONA dimensions, not historical run provenance."""

import argparse
import ast
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Mapping


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def recover_dimensions(state: Mapping[str, Any]) -> dict[str, Any]:
    """Infer dimensions from actual tensors and reject inconsistent layers."""
    conv = state['emg_conv_blocks.0.conv1.weight'].shape
    heads, model, head_dim = state['transformer.layers.0.self_attn.w_q'].shape
    outs, out_dim = state['w_out.weight'].shape
    inner, inner_input = state['transformer.layers.0.linear1.weight'].shape
    relative = state['transformer.layers.0.self_attn.relative_positional.embeddings'].shape
    layers = sorted({int(m.group(1)) for key in state
                     if (m := re.match(r'transformer\.layers\.(\d+)\.', key))})
    if not layers or layers != list(range(len(layers))):
        raise ValueError('Transformer layer indices must be contiguous from zero')
    if not (conv[0] == model == out_dim == inner_input == heads * head_dim):
        raise ValueError('Inconsistent model dimensions')
    if relative[0] != heads or relative[2:] != (head_dim, 1) or relative[1] % 2 != 1:
        raise ValueError('Unsupported relative positional embedding shape')
    for layer in layers:
        prefix = f'transformer.layers.{layer}.'
        if tuple(state[prefix + 'self_attn.w_q'].shape) != (heads, model, head_dim):
            raise ValueError('Inconsistent attention dimensions across layers')
        if tuple(state[prefix + 'linear1.weight'].shape) != (inner, model):
            raise ValueError('Inconsistent feedforward dimensions across layers')
    return dict(input_channels=conv[1], d_model=model, num_heads=heads,
                attn_layers=len(layers), d_inner=inner, num_outs=outs,
                relative_positional_distance=(relative[1] + 1) // 2,
                latent_affine='emg_latent_norm.weight' in state)


def source_phone_tokens(path: Path) -> list[str]:
    """Read the literal phoneme branch without importing training dependencies."""
    return phone_tokens_from_source(path.read_text(encoding='utf-8'))


def phone_tokens_from_source(source: str) -> list[str]:
    tree = ast.parse(source)
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == 'TextTransform')
    for node in ast.walk(cls):
        if isinstance(node, ast.If) and ast.unparse(node.test) == 'self.togglePhones':
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) and any(
                    ast.unparse(target) == 'self.chars' for target in stmt.targets
                ):
                    value = stmt.value
                    if not isinstance(value, ast.BinOp) or not isinstance(value.op, ast.Add):
                        raise ValueError('Phoneme token expression changed; review required')
                    tokens = ast.literal_eval(value.left) + ast.literal_eval(value.right)
                    if not all(isinstance(token, str) for token in tokens):
                        raise ValueError('Non-string token')
                    return tokens + ['_']
    raise ValueError('No literal phoneme token list found')


def recover_training_state(checkpoint: Mapping[str, Any], metrics: Path) -> dict[str, Any]:
    """Keep saved state separate from settings only inferred from current code."""
    loops = checkpoint.get('loops', {}).get('fit_loop', {})
    groups = [{key: value for key, value in group.items() if key != 'params'}
              for optimizer in checkpoint.get('optimizer_states', [])
              for group in optimizer['param_groups']]
    result = {
        'epoch_zero_based': checkpoint.get('epoch'),
        'global_step': checkpoint.get('global_step'),
        'optimizer_parameter_groups': groups,
        'completed_training_batches_total': loops.get('epoch_loop.batch_progress', {})
            .get('total', {}).get('completed'),
        'completed_training_batches_last_epoch': loops.get('epoch_loop.batch_progress', {})
            .get('current', {}).get('completed'),
        'completed_validation_batches_last_epoch': loops.get('epoch_loop.val_loop.batch_progress', {})
            .get('current', {}).get('completed'),
        'scheduler_state': checkpoint.get('lr_schedulers'),
    }
    if metrics.exists():
        with metrics.open(encoding='utf-8', newline='') as handle:
            rows = list(csv.DictReader(handle))
        summary = {}
        for key in ('train/cross_contrastive_loss', 'train/supervised_contrastive_loss',
                    'val/silent_emg_wer', 'val/vocal_emg_wer', 'val/wer'):
            values = [float(row[key]) for row in rows if row.get(key)]
            summary[key] = {'count': len(values), 'min': min(values) if values else None,
                            'max': max(values) if values else None,
                            'last': values[-1] if values else None}
        result['metrics'] = {'path': str(metrics), 'sha256': sha256(metrics), 'summary': summary}
    return result


def source_provenance(repo: Path) -> dict[str, Any]:
    def git(*arguments: str) -> str:
        return subprocess.check_output(['git', '-C', str(repo), *arguments],
                                       text=True, encoding='utf-8').strip()

    training_path = 'icml_models_local_version.py'
    assignments = {}
    wanted = {'togglePhones', 'learning_rate', 'white_noise_sd', 'constant_offset_sd',
              'use_dtw', 'use_crossCon', 'use_supTcon', 'weight_decay', 'latent_affine',
              'max_len', 'seqlen', 'audio_lambda', 'emg_lambda'}
    tree = ast.parse((repo / training_path).read_text(encoding='utf-8'))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    assignments[target.id] = ast.literal_eval(node.value)
    head_tokens_source = git('show', 'HEAD:data_utils.py')
    current_token_ast = ast.dump(next(node for node in ast.parse(
        (repo / 'data_utils.py').read_text(encoding='utf-8')).body
        if isinstance(node, ast.ClassDef) and node.name == 'TextTransform'))
    head_token_ast = ast.dump(next(node for node in ast.parse(head_tokens_source).body
                                  if isinstance(node, ast.ClassDef) and node.name == 'TextTransform'))
    return {
        'head': git('rev-parse', 'HEAD'),
        'local_training_entry_assignments': assignments,
        'training_entry_uncommitted_diff': git('diff', '--', training_path),
        'training_entry_history': git('log', '--all', '--date=iso', '--format=%H %ad %s',
                                      '--', training_path).splitlines(),
        'current_TextTransform_matches_HEAD_AST': current_token_ast == head_token_ast,
        'current_phone_tokens_match_HEAD': (
            source_phone_tokens(repo / 'data_utils.py') == phone_tokens_from_source(head_tokens_source)),
        'checkpoint_to_commit_link': 'Not recorded; Git history supports candidates only.',
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import torch

    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    state = checkpoint['state_dict']
    repo = Path(__file__).resolve().parent
    config = recover_dimensions(state)
    tokens = source_phone_tokens(repo / 'data_utils.py')
    if len(tokens) != config['num_outs']:
        raise ValueError('Current phoneme vocabulary does not match output width')
    report = {
        'status': 'reconstructed_candidate_not_historical_config',
        'checkpoint': str(args.checkpoint.resolve()),
        'checkpoint_sha256': sha256(args.checkpoint),
        'saved_lightning_version': checkpoint.get('pytorch-lightning_version'),
        'saved_training_state': recover_training_state(
            checkpoint, args.checkpoint.parent.parent / 'metrics.csv'),
        'git_and_local_source_evidence': source_provenance(repo),
        'tensor_derived': config,
        'current_source_candidate': {
            'tokens_with_blank_last': tokens, 'blank_id': len(tokens) - 1,
            'resblock_beta': 2 ** -0.5, 'dropout': 0.2,
            'beam_size': 150, 'lm_weight': 2, 'sil_token': '|',
            'sample_rate_hz': 1000, 'raw_resample_hz': 689.06,
            'feature_resample_hz': 516.79,
            'raw_normalization': 'x / 20, then 50 * tanh(x / 50)',
            'crop': 'neighbor-context filtering; audio-length-dependent crop',
        },
        'source_sha256': {name: sha256(repo / name) for name in (
            'architecture.py', 'transformer.py', 'data_utils.py', 'read_emg.py',
            'icml_models_local_version.py')},
        'asset_candidates': {name: {'path': str(repo / name),
                                   'sha256': sha256(repo / name)}
                             for name in ('cmudict.txt', 'lm.binary')},
        'local_kenlm_build': {
            name: sha256(repo / 'kenlm/build/lib.win-amd64-cpython-310' / name)
            for name in ('kenlm.cp310-win_amd64.pyd', 'kenlm.dll')
            if (repo / 'kenlm/build/lib.win-amd64-cpython-310' / name).exists()
        },
        'unresolved': [
            'Exact historical source revision and token ordering are not stored.',
            'Source-derived non-tensor settings require historical confirmation.',
            'Current local training script points lm_directory to silent_speech, '
            'but candidate assets were found in silent_speech2 instead.',
            'Candidate dictionary/LM identity with training is not established.',
            'Random seed, exact data/cache versions, original precision and run config were not saved.',
            'Current config forward compatibility does not establish historical source identity.',
            'Audio synthesis contract is unavailable for this text/phoneme checkpoint.',
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(config, indent=2))
    print('Wrote candidate manifest; historical provenance remains unresolved.')


if __name__ == '__main__':
    main()
