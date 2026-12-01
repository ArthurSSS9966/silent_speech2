"""Opt-in complete homophone trie; leave TorchAudio and the default unchanged."""

from collections import defaultdict
from copy import copy
from pathlib import Path
from typing import Any

from flashlight.lib.text.decoder import (CriterionType, LexiconDecoder,
                                        LexiconDecoderOptions, SmearingMode, Trie)
from flashlight.lib.text.dictionary import load_words


def complete_decoder(template: Any, lexicon: Path, beam: int = 150) -> tuple[Any, dict]:
    """Preserve every original pronunciation label with the installed binding API.

    Flashlight Trie.insert stops adding labels after six. Its bound TrieNode
    vector setters support the full label/score lists. No library patch, global
    monkeypatch, vocabulary addition, reference text or LM change is involved.
    This adapter matches the frozen beam150/weight2/word0/log_add=False recipe.
    """
    lexicon_words = load_words(str(lexicon))
    tokens = template.tokens_dict
    words = template.word_dict
    lm = template.lm
    groups: dict[tuple[int, ...], list[tuple[int, float]]] = defaultdict(list)
    state = lm.start(False)
    for word, spellings in lexicon_words.items():
        label = words.get_index(word)
        _, score = lm.score(state, label)
        for spelling in spellings:
            groups[tuple(tokens.get_index(token) for token in spelling)].append((label, float(score)))
    silence = tokens.get_index("|")
    trie = Trie(tokens.index_size(), silence)
    all_labels, capped_labels = set(), set()
    for spelling, entries in groups.items():
        labels = [label for label, _ in entries]
        scores = [score for _, score in entries]
        node = trie.insert(list(spelling), labels[0], scores[0])
        node.labels = labels
        node.scores = scores
        if trie.search(list(spelling)).labels != labels or len(node.scores) != len(scores):
            raise RuntimeError("Installed trie binding did not retain all labels")
        all_labels.update(labels)
        capped_labels.update(labels[:6])
    trie.smear(SmearingMode.MAX)
    options = LexiconDecoderOptions(beam_size=beam, beam_size_token=tokens.index_size(),
                                    beam_threshold=50, lm_weight=2, word_score=0,
                                    unk_score=float("-inf"), sil_score=0, log_add=False,
                                    criterion_type=CriterionType.CTC)
    result = copy(template)
    result.decoder = LexiconDecoder(options, trie, lm, silence, template.blank,
                                    words.get_index("<unk>"), [], False)
    result._complete_trie = trie
    audit = dict(pronunciation_groups=len(groups),
                 over_capacity_groups=sum(len(values) > 6 for values in groups.values()),
                 restored_pronunciation_labels=sum(max(0, len(values) - 6) for values in groups.values()),
                 unreachable_words_under_cap=[words.get_entry(i) for i in sorted(all_labels - capped_labels)],
                 original_vocabulary_words=len(all_labels),
                 complete_vocabulary_words=len(all_labels),
                 vocabulary_added=False, library_modified=False)
    return result, audit
