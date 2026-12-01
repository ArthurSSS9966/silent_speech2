"""Decode one paired dataset EMG bundle with a reconstructed MONA config."""

import argparse
import json
from pathlib import Path

import torch

from kenlm_adapter import make_decoder
from mona_cpu import MONACPU, prepare_emg
from recover_mona_config import recover_dimensions, source_phone_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--emg_file', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    repo = Path(__file__).resolve().parent
    parser.add_argument('--lexicon', type=Path, default=repo / 'cmudict.txt')
    parser.add_argument('--lm', type=Path, default=repo / 'lm.binary')
    parser.add_argument('--kenlm-module-dir', type=Path)
    parser.add_argument('--lm-word-case', choices=('lower', 'preserve'), default='lower')
    parser.add_argument('--beta', type=float, default=2 ** -0.5)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--max-frames', type=int, default=2000)
    parser.add_argument('--hifigan_checkpoint', type=Path)
    args = parser.parse_args()
    if args.hifigan_checkpoint:
        parser.error('This checkpoint produces phoneme logits, not HiFi-GAN mel features.')
    if args.threads < 1 or args.max_frames < 1:
        parser.error('threads and max-frames must be positive')
    torch.set_num_threads(args.threads)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    config = recover_dimensions(checkpoint['state_dict'])
    model = MONACPU(config, beta=args.beta).eval()
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    del checkpoint
    x, preprocessing = prepare_emg(args.emg_file)
    if len(x) // 8 > args.max_frames:
        parser.error('Recording exceeds max-frames; review CPU attention memory before increasing it.')
    tokens = source_phone_tokens(repo / 'data_utils.py')
    if len(tokens) != config['num_outs']:
        parser.error('Source token vocabulary and checkpoint output width differ')
    with torch.inference_mode():
        emissions = model(torch.from_numpy(x).unsqueeze(0)).contiguous()
    if not torch.isfinite(emissions).all():
        raise ValueError('Non-finite checkpoint output')
    decoder, lm = make_decoder(args.lexicon, args.lm, tokens, args.kenlm_module_dir,
                               args.lm_word_case)
    hypotheses = decoder(emissions)
    words = hypotheses[0][0].words if hypotheses[0] else []
    greedy = torch.unique_consecutive(emissions[0].argmax(dim=-1)).tolist()
    phonemes = [tokens[i] for i in greedy if i != len(tokens) - 1]
    reference_file = args.emg_file.with_name(args.emg_file.name.replace('_emg.npy', '_info.json'))
    reference = json.loads(reference_file.read_text(encoding='utf-8')).get('text')
    result = {'transcript': ' '.join(words), 'reference': reference,
              'greedy_phonemes': phonemes, 'strict_load': True, 'device': 'cpu',
              'tensor_config': config, 'beta_source_candidate': args.beta,
              'preprocessing': preprocessing, 'emissions_shape': list(emissions.shape),
              'blank_argmax_fraction': (emissions.argmax(-1) == len(tokens) - 1).float().mean().item(),
              'lm_coverage': lm.coverage(),
              'historical_config_verified': False,
              'scope': 'One dataset sample using current-source reconstruction; not a benchmark WER result.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(result['transcript'])


if __name__ == '__main__':
    main()
