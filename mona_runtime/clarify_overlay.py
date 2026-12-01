"""Conservative postprocessor for confirmed English text; direct answers remain untouched."""
import re

from mona_runtime.confirmed_policy import grounded_question

VALUE_CHOICE_ALLOWED = re.compile(
    r"\b(?:either|whichever|up to|at least|at most|between|any of|acceptable|both|range|"
    r"choose|compare|whether|difference|smaller|larger|options|approximately|alternatives)\b", re.I)
REFERENT_PAIR = re.compile(
    r"\b(?:an?|the|my|our)\s+([\w-]+(?:\s+[\w-]+){0,3}?)\s+(?:and|or)\s+"
    r"(?:an?|the|my|our)\s+([\w-]+(?:\s+[\w-]+){0,3})\s*[.!?]?\s*$", re.I)
META = re.compile(r"\b(?:quote|repeat|translate|rewrite|rephrase|spelling|grammar|lowercase|uppercase|"
                  r"capitalize|pronounce|punctuate|definition of the phrase)\b", re.I)


def overlay(text: str, history: list[dict], baseline: str) -> tuple[str, str]:
    """Override only if a missing/conflicting slot can be grounded. Never fill it."""
    t = " ".join(text.lower().replace("\u2019", "'").strip(" .?!").split())
    if (META.search(t) or VALUE_CHOICE_ALLOWED.search(t) or
            (history and "next" in history[-1]["question"].lower() and META.search(history[-1]["question"]))):
        return baseline, "unchanged"
    if q := grounded_question(text, history):
        return q, "explicit-slot"
    if not history and re.fullmatch(r"(?:what (?:for|purpose)|for what|why(?: is that)?)", t):
        return "What action or suggestion are you asking the purpose of?", "missing-purpose"
    if re.search(r"\b(?:meet|wait|arrive|pick \w+ up|drop \w+ off)\b.*\b(?:at|near|outside|inside)(?: the| a| my)?$", t):
        return "Which location did you mean?", "missing-location"
    if history and re.search(r"\b(?:it|that one|this one)\b", t):
        # Use only an explicit pair at the end of the last user turn, never names invented by the model.
        pair = REFERENT_PAIR.search(history[-1]["question"])
        if pair and pair[1].lower() != pair[2].lower():
            return f'Do you mean the {pair[1]} or the {pair[2]}?', "explicit-context-pair"
    return baseline, "unchanged"
