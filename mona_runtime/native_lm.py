"""Existing native Flashlight KenLM bridge with an index-preserving case map."""

from pathlib import Path
from typing import Any

from flashlight.lib.text.dictionary import Dictionary, create_word_dict, load_words
from torchaudio.models.decoder import ctc_decoder

from kenlm_adapter import load_kenlm


def native_decoder(lexicon: Path, model: Path, tokens: list[str], module: Path | None,
                   beam: int = 150) -> tuple[Any, Any, Any]:
    # Register the already-built KenLM DLL before importing the optional bridge.
    # TorchAudio may have cached _KenLM=None on its earlier import; pass the
    # native LM object explicitly instead of modifying global import state.
    load_kenlm(module)
    from flashlight.lib.text.decoder.kenlm import KenLM
    upper = create_word_dict(load_words(str(lexicon)))
    names = [upper.get_entry(i) for i in range(upper.index_size())]
    lowered = [name.lower() for name in names]
    if len(set(lowered)) != len(lowered):
        raise ValueError("Lowercase collisions would change native word indices")
    lower = Dictionary(lowered)
    if any(lower.get_entry(i) != lowered[i] for i in range(len(lowered))):
        raise ValueError("Native LM case map changed word indices")
    lm = KenLM(str(model), lower)
    decoder = ctc_decoder(lexicon=str(lexicon), tokens=tokens, lm=lm, blank_token="_", sil_token="|",
                          nbest=1, lm_weight=2, word_score=0, beam_size=beam)
    if any(decoder.word_dict.get_entry(i) != names[i] for i in range(len(names))):
        raise ValueError("Acoustic decoder word indices differ from the native LM")
    return decoder, lm, (upper, lower)
