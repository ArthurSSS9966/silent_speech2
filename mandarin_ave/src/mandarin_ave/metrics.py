"""Sequence error rates for unit decoding."""

from __future__ import annotations

from collections.abc import Sequence


def edit_distance(reference: Sequence, hypothesis: Sequence) -> int:
    """Levenshtein distance with unit costs."""
    previous = list(range(len(hypothesis) + 1))
    for i, ref in enumerate(reference, start=1):
        current = [i]
        for j, hyp in enumerate(hypothesis, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ref != hyp)))
        previous = current
    return previous[-1]


def error_rate(references: Sequence[Sequence], hypotheses: Sequence[Sequence]) -> float:
    """Total edits divided by total reference length."""
    edits = sum(edit_distance(r, h) for r, h in zip(references, hypotheses))
    return edits / max(1, sum(len(r) for r in references))


def matched_units(reference: Sequence, hypothesis: Sequence) -> list[bool]:
    """For each reference item, whether the alignment pairs it with an equal item.

    The alignment has the minimum number of edits and, among those, the most
    exact matches, so the result does not depend on how ties are traced.
    """
    rows, cols = len(reference) + 1, len(hypothesis) + 1
    # best[i][j] = (edits, -matches) for the first i reference and j hypothesis items
    best = [[(0, 0)] * cols for _ in range(rows)]
    for i in range(1, rows):
        best[i][0] = (i, 0)
    for j in range(1, cols):
        best[0][j] = (j, 0)

    def options(i: int, j: int) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
        same = reference[i - 1] == hypothesis[j - 1]
        pair, delete, insert = best[i - 1][j - 1], best[i - 1][j], best[i][j - 1]
        return ((pair[0] + (not same), pair[1] - same), (delete[0] + 1, delete[1]),
                (insert[0] + 1, insert[1]))

    for i in range(1, rows):
        for j in range(1, cols):
            best[i][j] = min(options(i, j))
    matched = [False] * len(reference)
    i, j = len(reference), len(hypothesis)
    while i > 0 and j > 0:
        pair, delete, _ = options(i, j)
        if best[i][j] == pair:
            matched[i - 1] = reference[i - 1] == hypothesis[j - 1]
            i, j = i - 1, j - 1
        elif best[i][j] == delete:
            i -= 1
        else:
            j -= 1
    return matched


def collapse_ctc(frame_labels: Sequence[int], blank: int = 0) -> list[int]:
    """Greedy CTC decoding of one utterance: merge repeats, drop blanks."""
    output = []
    previous = blank
    for label in frame_labels:
        if label != previous and label != blank:
            output.append(int(label))
        previous = label
    return output
