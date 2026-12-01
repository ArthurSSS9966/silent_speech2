"""Versioned target hygiene; never silently rewrite a frozen prepared dataset."""

import re
from typing import Callable

from unidecode import unidecode


def normalize_phone_text(text: str) -> str:
    """Preserve contractions and separate dash-joined words before G2P."""
    normalized = unidecode(text)
    normalized = re.sub(r"[-/]+", " ", normalized)
    return " ".join(normalized.split())


def canonical_phone_targets(text: str, g2p: Callable, tokens: list[str]) -> list[int]:
    """Build single interword separators, excluding punctuation-only pseudo-words.

    This is a new target convention, not a compatible edit to historical labels.
    Callers must create a separately versioned preparation and retain old scores.
    """
    if "|" not in tokens or tokens[-1] != "_":
        raise ValueError("Expected explicit word-separator and final CTC blank")
    output = []
    separator = tokens.index("|")
    for original in g2p(normalize_phone_text(text)):
        phone = re.sub(r"\d+", "", original).upper()
        if phone.isspace():
            if output and output[-1] != separator:
                output.append(separator)
        elif not any(char.isalpha() for char in phone):
            continue
        elif phone not in tokens or phone == "_":
            raise ValueError(f"Unsupported G2P output {original!r}")
        else:
            output.append(tokens.index(phone))
    if output and output[-1] == separator:
        output.pop()
    if not output:
        raise ValueError("No phonetic target remains")
    return output
