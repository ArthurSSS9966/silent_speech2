"""Sentence table, toneless initial/final units and sentence hold-out for AVE-Speech."""

from __future__ import annotations

import random
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_SHEET_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"

# Two-letter initials first so that "zh" is not read as "z" + "h...".
INITIALS: tuple[str, ...] = (
    "zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
    "j", "q", "x", "r", "z", "c", "s", "y", "w",
)
SILENCE_INDEX = 100  # the corpus' "(no instruction)" recording


@dataclass(frozen=True)
class Sentence:
    """One prompt of the corpus."""

    index: int
    text: str
    syllables: tuple[str, ...]
    tones: tuple[int, ...]

    @property
    def units(self) -> tuple[str, ...]:
        """Toneless initial/final sequence, e.g. ``wo e le`` -> ``w o e l e``."""
        return tuple(unit for syllable in self.syllables for unit in split_syllable(syllable))


def split_syllable(syllable: str) -> tuple[str, ...]:
    """Split toneless pinyin into its initial and final.

    The spelling is normalised to pronunciation where pinyin reuses a letter:
    ``u`` after j/q/x/y is the front vowel (written ``v`` here), and ``i`` after
    z/c/s and after zh/ch/sh/r are two different apical vowels (``ii``, ``iii``).
    A syllable without an initial returns only its final.
    """
    for initial in INITIALS:
        if syllable.startswith(initial) and len(syllable) > len(initial):
            final = syllable[len(initial):]
            if initial in {"j", "q", "x", "y"} and final.startswith("u"):
                final = "v" + final[1:]
            if final == "i" and initial in {"z", "c", "s"}:
                final = "ii"
            if final == "i" and initial in {"zh", "ch", "sh", "r"}:
                final = "iii"
            return initial, final
    return (syllable,)


def _sheet_rows(path: Path) -> list[list[str]]:
    """Read the first worksheet of an .xlsx file with the standard library only."""
    tag = f"{{{_SHEET_NS}}}"
    with zipfile.ZipFile(path) as archive:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in root.findall(f"{tag}si"):
                shared.append("".join(node.text or "" for node in item.iter(f"{tag}t")))
        sheet = sorted(n for n in archive.namelist() if n.startswith("xl/worksheets/sheet"))[0]
        rows = []
        for row in ET.fromstring(archive.read(sheet)).iter(f"{tag}row"):
            cells = []
            for cell in row.findall(f"{tag}c"):
                value = cell.find(f"{tag}v")
                inline = cell.find(f"{tag}is")
                if cell.get("t") == "s" and value is not None:
                    cells.append(shared[int(value.text)])
                elif inline is not None:
                    cells.append("".join(node.text or "" for node in inline.iter(f"{tag}t")))
                else:
                    cells.append(value.text if value is not None and value.text else "")
            rows.append(cells)
    return rows


def load_sentences(table: Path) -> list[Sentence]:
    """Load the spoken prompts from ``phonetic_transcription.xlsx``.

    The silence recording (index 100) has no transcription and is left out.
    """
    sentences = []
    for cells in _sheet_rows(table):
        if len(cells) < 4 or not cells[0].startswith("#") or cells[2].strip() == "None":
            continue
        syllables = tuple(cells[2].split())
        tones = tuple(int(t) for t in cells[3].split())
        if len(syllables) != len(tones) or len(syllables) != len(cells[1]):
            raise ValueError(f"Characters, pinyin and tones disagree in row {cells[0]}")
        sentences.append(Sentence(int(cells[0][1:]), cells[1], syllables, tones))
    if len({s.index for s in sentences}) != len(sentences):
        raise ValueError("Duplicate sentence index")
    return sentences


def unit_inventory(sentences: list[Sentence]) -> list[str]:
    """All units used by the corpus, sorted, for a stable CTC label order."""
    return sorted({unit for sentence in sentences for unit in sentence.units})


def choose_heldout_sentences(sentences: list[Sentence], count: int = 20,
                             min_train_support: int = 3, seed: int = 0) -> list[int]:
    """Pick sentences to keep out of training without orphaning any unit.

    A held-out sentence is only useful for testing if the model has seen each
    of its initials and finals elsewhere. Candidates are visited in a seeded
    random order and accepted when every unit of every held-out sentence still
    occurs in at least ``min_train_support`` remaining training sentences.
    Sentence lengths are kept in proportion to the corpus.

    Returns:
        Sorted sentence indices of the held-out set.
    """
    by_length = Counter(len(s.syllables) for s in sentences)
    quota = {length: round(count * n / len(sentences)) for length, n in by_length.items()}
    # Rounding can miss the total by one or two; give the remainder to the commonest lengths.
    for length, _ in by_length.most_common():
        if sum(quota.values()) == count:
            break
        quota[length] += 1 if sum(quota.values()) < count else -1

    order = list(sentences)
    random.Random(seed).shuffle(order)
    chosen: list[Sentence] = []

    def supported(candidate_set: list[Sentence]) -> bool:
        held = {s.index for s in candidate_set}
        support = Counter(unit for s in sentences if s.index not in held for unit in set(s.units))
        return all(support[unit] >= min_train_support for s in candidate_set for unit in s.units)

    for sentence in order:
        if len(chosen) == count:
            break
        length = len(sentence.syllables)
        if sum(len(s.syllables) == length for s in chosen) >= quota[length]:
            continue
        if supported(chosen + [sentence]):
            chosen.append(sentence)
    if len(chosen) != count:
        raise ValueError(f"Only {len(chosen)} sentences satisfy the support constraint")
    return sorted(s.index for s in chosen)


def heldout_report(sentences: list[Sentence], heldout: list[int]) -> dict[str, float | int]:
    """Describe how new the held-out sentences are relative to training."""
    held = set(heldout)
    train_syllables = {syl for s in sentences if s.index not in held for syl in s.syllables}
    train_pairs = {pair for s in sentences if s.index not in held
                   for pair in zip(s.syllables, s.syllables[1:])}
    tokens = [syl for s in sentences if s.index in held for syl in s.syllables]
    pairs = [pair for s in sentences if s.index in held for pair in zip(s.syllables, s.syllables[1:])]
    return {
        "heldout_sentences": len(held),
        "heldout_syllable_tokens": len(tokens),
        "syllable_tokens_unseen_in_training": sum(t not in train_syllables for t in tokens),
        "syllable_pairs": len(pairs),
        "syllable_pairs_unseen_in_training": sum(p not in train_pairs for p in pairs),
    }
