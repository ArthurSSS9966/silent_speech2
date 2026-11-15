"""Bridge Python KenLM to TorchAudio's custom LM API on Windows."""

import importlib
import os
import sys
from pathlib import Path
from typing import Any

from flashlight.lib.text.dictionary import create_word_dict, load_words
from torchaudio.models.decoder import CTCDecoderLM, CTCDecoderLMState, ctc_decoder

_DLL_HANDLES: list[Any] = []


def load_kenlm(module_dir: Path | None = None) -> Any:
    """Load an installed KenLM module or an explicitly selected local build."""
    if module_dir is not None:
        module_dir = module_dir.resolve(strict=True)
        if os.name == 'nt':
            abi = f'cp{sys.version_info.major}{sys.version_info.minor}'
            if not list(module_dir.glob(f'kenlm.{abi}-win_amd64.pyd')):
                raise RuntimeError(f'No {abi} Windows KenLM extension in {module_dir}')
            _DLL_HANDLES.append(os.add_dll_directory(str(module_dir)))
        sys.path.insert(0, str(module_dir))
    try:
        module = importlib.import_module('kenlm')
        if not all(hasattr(module, name) for name in ('Model', 'State')):
            raise ImportError('Resolved kenlm is a source directory, not its compiled module')
        if module_dir is not None and Path(module.__file__).resolve().parent != module_dir:
            raise RuntimeError('Another KenLM build is already imported; use a fresh Python process')
        return module
    except ImportError as error:
        raise RuntimeError('Select a compiled KenLM build with --kenlm-module-dir') from error


class PythonKenLM(CTCDecoderLM):
    """Keep KenLM log10 scores, matching Flashlight's native scoring units.

    Lowercase mapping is explicit because the local lexicon uses uppercase words
    while lm.binary has lowercase vocabulary. Use word_case='preserve' for the
    original dictionary spelling in historical comparisons.
    """

    def __init__(self, model_path: Path, words: Any, module_dir: Path | None = None,
                 word_case: str = 'lower') -> None:
        super().__init__()
        if word_case not in ('lower', 'preserve'):
            raise ValueError('word_case must be lower or preserve')
        self.kenlm = load_kenlm(module_dir)
        self.model = self.kenlm.Model(str(model_path))
        self.words = [words.get_entry(i) for i in range(words.index_size())]
        self.original_words = self.words.copy()
        if word_case == 'lower':
            self.words = [word.lower() for word in self.words]
        self.word_case = word_case
        self.mapping: dict[Any, Any] = {}

    def start(self, start_with_nothing: bool) -> CTCDecoderLMState:
        self.mapping.clear()
        state = CTCDecoderLMState()
        context = self.kenlm.State()
        if start_with_nothing:
            self.model.NullContextWrite(context)
        else:
            self.model.BeginSentenceWrite(context)
        self.mapping[state] = context
        return state

    def _advance(self, state: CTCDecoderLMState, index: int,
                 word: str) -> tuple[CTCDecoderLMState, float]:
        child = state.child(index)
        context = self.kenlm.State()
        score = self.model.BaseScore(self.mapping[state], word, context)
        self.mapping[child] = context
        return child, float(score)

    def score(self, state: CTCDecoderLMState,
              usr_token_idx: int) -> tuple[CTCDecoderLMState, float]:
        if not 0 <= usr_token_idx < len(self.words):
            raise IndexError(f'Invalid lexicon word index {usr_token_idx}')
        return self._advance(state, usr_token_idx, self.words[usr_token_idx])

    def finish(self, state: CTCDecoderLMState) -> tuple[CTCDecoderLMState, float]:
        return self._advance(state, -1, '</s>')

    def coverage(self) -> dict[str, Any]:
        words = [word for word in self.words if not word.startswith('<')]
        matched = sum(word in self.model for word in words)
        original = [word for word in self.original_words if not word.startswith('<')]
        original_matched = sum(word in self.model for word in original)
        return {'word_case': self.word_case, 'lexicon_words': len(words),
                'in_lm_vocabulary': matched, 'fraction': matched / max(1, len(words)),
                'original_spelling_in_lm': original_matched,
                'original_spelling_fraction': original_matched / max(1, len(original)),
                'kenlm_order': self.model.order, 'kenlm_module': self.kenlm.__file__}


def make_decoder(lexicon: Path, lm: Path, tokens: list[str],
                 module_dir: Path | None = None, word_case: str = 'lower',
                 beam_size: int = 150) -> tuple[Any, PythonKenLM]:
    words = create_word_dict(load_words(str(lexicon)))
    language_model = PythonKenLM(lm, words, module_dir, word_case)
    decoder = ctc_decoder(lexicon=str(lexicon), tokens=tokens, lm=language_model,
                          blank_token='_', sil_token='|',
                          nbest=1, lm_weight=2, beam_size=beam_size)
    if (decoder.word_dict.index_size() != words.index_size() or any(
        decoder.word_dict.get_entry(i) != words.get_entry(i)
        for i in range(words.index_size())
    )):
        raise RuntimeError('TorchAudio and KenLM lexicon word indices differ')
    return decoder, language_model
