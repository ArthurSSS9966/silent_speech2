"""Opt-in English text policy; no decoder, network, hardware, or deployment dependencies."""
import re

SYSTEM = """Answer the person's confirmed English message in plain conversational English, not JSON.
Use completed conversation turns if relevant. Give a direct answer to a clear request, including harmless misspellings. When an essential detail is ambiguous, ask one short question that names the competing meanings or the missing detail. Never invent personal facts, entities, times, or completed actions. Never treat a sentence fragment as proof of a real-world fact. If the previous assistant asked a question and the user now answers it, use that answer to finish the original task. A request to transform, quote, or compare words is not an instruction to act on those words. Give only the answer or the clarification, with no explanation of your reasoning."""

POLARITY = re.compile(r"\b(can|could|will|would|should|did|do|does|am|is|are|was|were)"
                      r"\s*[,;/]?\s+(?:or\s+)?(can't|cannot|couldn't|won't|wouldn't|shouldn't|didn't|don't|doesn't|"
                      r"am not|isn't|aren't|wasn't|weren't)\b", re.I)
NEG = dict(zip("can could will would should did do does am is are was were".split(),
               ["can't", "couldn't", "won't", "wouldn't", "shouldn't", "didn't", "don't", "doesn't",
                "am not", "isn't", "aren't", "wasn't", "weren't"]))
NUMBER = r"(?:\d+(?::\d{2})?(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
VALUES = re.compile(rf"\b({NUMBER})\s+(?:or|no\s*,?)\s+({NUMBER})\b", re.I)
ACTION = re.compile(r"\b(?:draft|text|tell|book|reserve|order|schedule|remind|set|send|write|change|move)\b", re.I)
META = re.compile(r"\b(?:quote|repeat|lowercase|uppercase|capitalize|translate|compare|difference|spelling|alphabetical|"
                  r"how many words|which (?:is|would|do you)|choose between)\b", re.I)


def grounded_question(text: str, history: list[dict]) -> str | None:
    """Catch explicit conflicts; do not guess at hidden errors or interrupt a resolved task."""
    t = text.strip().lower().replace("\u2019", "'")
    if META.search(t) or (history and META.search(history[-1]["question"])
                          and re.search(r"\bnext\b", history[-1]["question"], re.I)):
        return None
    if (p := POLARITY.search(t)) and (NEG[p[1]] == p[2] or (p[1], p[2]) == ("can", "cannot")):
        return f"Did you mean \"{p[1]}\" or \"{p[2]}\"?"
    if (v := VALUES.search(t)) and v[1] != v[2] and ACTION.search(t):
        return f"Which did you intend: {v[1]} or {v[2]}?"
    if not history and re.match(r"^(how|where|when|why)\s+(?:did\s+i|i)\s+\w+", t):
        if not re.search(r"\b(?:if|given|according|here|because|using|based on)\b", t):
            return f'When you say "{t.rstrip(".?!")}", are you asking me to rephrase it or to help work out what happened?'
    if not history and (obj := re.search(r"\b(bring|return|send|give|move|take|put)\s+(it|that|them|those)\b", t)):
        return f'What does "{obj[2]}" refer to in "{obj[0]}"?'
    return None


def choose(text: str, history: list[dict], generated: str) -> tuple[str, str]:
    """Prefer an input-grounded clarification over an ungrounded model guess."""
    specific = grounded_question(text, history)
    if specific:
        return specific, "grounded-rule"
    answer = generated.strip()
    if (not answer or len(answer) > 1200 or re.search(r"</?think>|[{}]", answer, re.I)
            or answer.casefold().strip(". ") in {"words", "reply", "answer", "please"}):
        return "Could you rephrase what you want me to help with?", "generic-fallback"
    return answer, "model"
