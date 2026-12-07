"""Vocabulary boosting for Whisper.

Whisper has no hotword API, so accuracy on names/jargon comes from two
mechanisms that complement each other:

* a prompt prefix containing the terms (biases the decoder, ~60-80% hit rate),
* a phonetic post-corrector (deterministic, applied to finals and revisions).

The prompt budget is shared with the running context, so both are capped.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from .engine.base import Word, build_text

_PROMPT_LABELS = {
    "fr": "Vocabulaire",
    "en": "Vocabulary",
    "es": "Vocabulario",
    "de": "Vokabular",
    "it": "Vocabolario",
    "pt": "Vocabulário",
    "nl": "Vocabulaire",
}

_WORD_EDGES = re.compile(r"^(\W*)(.*?)(\W*)$", re.UNICODE)


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize(word: str) -> str:
    """Lowercase, accent-free, alphanumeric-only form used for matching."""
    return "".join(ch for ch in _strip_accents(word).lower() if ch.isalnum())


def phonetic_key(word: str) -> str:
    """Coarse cross-language phonetic signature (French/Spanish/English aware)."""
    text = normalize(word)
    if not text:
        return ""
    text = text.replace("ph", "f").replace("qu", "k").replace("ck", "k")
    text = text.replace("x", "ks").replace("ch", "S").replace("sh", "S")
    text = text.replace("gn", "ny")
    out: list[str] = []
    for index, char in enumerate(text):
        if char in "sz":
            char = "s"
        elif char in "bp":
            char = "p"
        elif char in "dt":
            char = "t"
        elif char in "kg":
            char = "k"
        elif char in "iye":
            char = "i"
        elif char in "ao":
            char = "a"
        elif char in "uw":
            char = "u"
        if out and out[-1] == char:
            continue
        out.append(char)
    key = "".join(out)
    # French silent endings: "macron" vs "macro" should still be close, but the
    # trailing consonant carries meaning, so only drop a final "e".
    return key.rstrip("e")


def _truncate(text: str, max_tokens: int) -> str:
    """Rough token estimate (4 chars/token) keeping the *end* of the context."""
    if not text:
        return ""
    limit = max(16, max_tokens * 4)
    text = text.strip()
    if len(text) <= limit:
        return text
    cut = text[-limit:]
    space = cut.find(" ")
    return cut[space + 1 :] if space != -1 else cut


@dataclass
class KeytermBooster:
    keyterms: list[str] = field(default_factory=list)
    min_similarity: float = 0.82
    enabled: bool = True
    context_tokens: int = 160
    keyterm_tokens: int = 80

    def __post_init__(self) -> None:
        self.keyterms = [term.strip() for term in self.keyterms if term and term.strip()]
        self._by_normalized = {normalize(term): term for term in self.keyterms}
        self._phonetic = [(phonetic_key(term), term) for term in self.keyterms]

    # -- prompt ------------------------------------------------------------
    @property
    def active(self) -> bool:
        return self.enabled and bool(self.keyterms)

    def prompt(self, context: str, language: str | None = None) -> str | None:
        parts: list[str] = []
        if self.active:
            terms = ", ".join(self.keyterms)
            if len(terms) > self.keyterm_tokens * 4:
                terms = terms[: self.keyterm_tokens * 4].rsplit(",", 1)[0]
            label = _PROMPT_LABELS.get((language or "en")[:2], "Vocabulary")
            parts.append(f"{label} : {terms}.")
        tail = _truncate(context, self.context_tokens)
        if tail:
            parts.append(tail)
        prompt = " ".join(parts).strip()
        return prompt or None

    # -- correction --------------------------------------------------------
    def _match(self, surface: str) -> str | None:
        core = normalize(surface)
        if len(core) < 4:
            return None
        exact = self._by_normalized.get(core)
        if exact:
            return exact
        key = phonetic_key(surface)
        if len(key) < 3:
            return None
        best: tuple[float, str] | None = None
        for other_key, term in self._phonetic:
            if not other_key:
                continue
            similarity = SequenceMatcher(None, key, other_key).ratio()
            length_ratio = min(len(key), len(other_key)) / max(len(key), len(other_key))
            if length_ratio < 0.7:
                continue
            if similarity >= self.min_similarity and (best is None or similarity > best[0]):
                best = (similarity, term)
        return best[1] if best else None

    def correct(self, words: list[Word]) -> tuple[list[Word], bool]:
        if not self.active:
            return words, False
        corrected: list[Word] = []
        changed = False
        for word in words:
            prefix, core, suffix = _WORD_EDGES.match(word.w).groups()  # type: ignore[union-attr]
            if len(core) < 4:
                corrected.append(word)
                continue
            # Only rewrite words the decoder was unsure about, or exact
            # (accent/case) matches. Rewriting confident words is how a
            # corrector starts inventing text.
            confident = (word.p or 0.0) >= 0.9
            target = self._match(core)
            if target is None or target == core:
                corrected.append(word)
                continue
            if confident and normalize(target) != normalize(core):
                corrected.append(word)
                continue
            corrected.append(Word(f"{prefix}{target}{suffix}", word.s, word.e, word.p))
            changed = True
        return corrected, changed

    def correct_text(self, text: str, words: list[Word] | None = None) -> tuple[str, bool]:
        if not self.active:
            return text, False
        if words:
            fixed, changed = self.correct(words)
            return build_text(fixed), changed
        tokens = [Word(token, 0.0, 0.0) for token in text.split()]
        fixed, changed = self.correct(tokens)
        return build_text(fixed), changed
