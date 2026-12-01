"""Smoke-test CPU dependencies and local data without claiming MONA decoding."""

import argparse
import json
import platform
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--emg_file', type=Path, required=True)
    parser.add_argument('--audio_file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lexicon', type=Path)
    parser.add_argument('--lm', type=Path)
    parser.add_argument('--kenlm-module-dir', type=Path)
    parser.add_argument('--lm-word-case', choices=('lower', 'preserve'), default='lower')
    args = parser.parse_args()
    if sys.version_info < (3, 10):
        raise RuntimeError('Python >=3.10 is required')
    import librosa
    import numpy as np
    import scipy
    import scipy.signal
    import soundfile
    import torch
    import torchaudio
    from transformer import TransformerEncoderLayer

    emg = np.load(args.emg_file, allow_pickle=False)
    if emg.ndim != 2 or emg.shape[1] != 8 or not np.isfinite(emg).all():
        raise ValueError('Expected a finite, numeric, eight-channel EMG recording')
    audio, sample_rate = torchaudio.load(str(args.audio_file), backend='soundfile')
    resampled = librosa.resample(audio[0].numpy(), orig_sr=sample_rate, target_sr=22050)
    b, a = scipy.signal.butter(3, 2, 'highpass', fs=1000)
    filtered = scipy.signal.filtfilt(b, a, emg, axis=0)
    torch.manual_seed(0)
    layer = TransformerEncoderLayer(32, 4, dim_feedforward=64,
                                    relative_positional=True,
                                    relative_positional_distance=100).eval()
    with torch.inference_mode():
        result = layer(torch.zeros(16, 1, 32))
    if not (torch.isfinite(result).all() and np.isfinite(filtered).all()
            and np.isfinite(resampled).all()):
        raise ValueError('Non-finite smoke-test output')
    decoder = {'importable': False, 'initialized': False}
    try:
        from torchaudio.models.decoder import ctc_decoder
        decoder = {'importable': True, 'initialized': False}
        if args.lexicon and args.lm:
            from recover_mona_config import source_phone_tokens
            tokens = source_phone_tokens(Path(__file__).resolve().parent / 'data_utils.py')
            from kenlm_adapter import make_decoder
            beam_decoder, language_model = make_decoder(
                args.lexicon, args.lm, tokens, args.kenlm_module_dir, args.lm_word_case)
            emissions = torch.full((1, 4, len(tokens)), -100.0)
            emissions[:, :, -1] = 0.0
            hypotheses = beam_decoder(emissions)
            decoder.update(initialized=True, synthetic_blank_decode_ran=True,
                           batch_results=len(hypotheses), lexicon=str(args.lexicon),
                           lm=str(args.lm), coverage=language_model.coverage())
    except (ImportError, OSError, RuntimeError) as error:
        decoder['error'] = str(error)
    report = {
        'python': platform.python_version(), 'executable': sys.executable,
        'versions': {module.__name__: module.__version__ for module in
                     (torch, torchaudio, np, scipy, soundfile, librosa)},
        'emg_shape': list(emg.shape), 'audio_shape': list(audio.shape),
        'audio_sample_rate': sample_rate, 'resampled_audio_samples': len(resampled),
        'cpu_transformer_shape': list(result.shape),
        'minimal_runtime_passed': True, 'ctc_lexicon_decoder': decoder,
        'scope': 'Dependency/data/component smoke only; not full MONA inference or loader parity.',
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
