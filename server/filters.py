"""Hallucination and repetition guards.

Whisper invents text on silence and gets stuck in repetition loops. Both are
cheap to detect and must be handled before anything reaches the UI: a wrong
final is worse than no final, and a revision that retracts invented text looks
like a bug to the user.
"""

from __future__ import annotations

import re
import unicodedata

# Phrases Whisper is known to emit over silence, mostly from its subtitle
# training data. Matched case-insensitively on the normalized text.
BLOCKLIST = (
    "sous-titres realises par la communaute d'amara.org",
    "sous-titres realises par amara.org",
    "sous-titrage societe radio-canada",
    "merci d'avoir regarde cette video",
    "n'oubliez pas de vous abonner",
    "abonnez-vous a la chaine",
    "subtitles by the amara.org community",
    "thanks for watching",
    "thank you for watching",
    "please subscribe to my channel",
    "subtitulos realizados por la comunidad de amara.org",
    "gracias por ver el video",
)
_BLOCKLIST_NORMALIZED = tuple(
    " ".join(
        "".join(
            ch
            for ch in unicodedata.normalize("NFKD", phrase)
            if not unicodedata.combining(ch)
        ).split()
    )
    for phrase in BLOCKLIST
)

_EDGE_JUNK = re.compile(r"^[\s\-–—.,;:!?…\"'«»()\[\]]+|[\s\-–—.,;:!?…\"'«»()\[\]]+$")
_ALPHA = re.compile(r"[^\W\d_]", re.UNICODE)


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(stripped.lower().split())


def clean_text(text: str) -> str:
    return _EDGE_JUNK.sub("", (text or "").strip()).strip()


def is_empty(text: str) -> bool:
    return not _ALPHA.search(text or "")


def has_repetition(text: str, max_word_repeat: int = 6, max_ngram_repeat: int = 3) -> bool:
    words = _normalize(text).split()
    if len(words) < 4:
        return False
    run = 1
    for previous, current in zip(words, words[1:]):
        run = run + 1 if current == previous else 1
        if run >= max_word_repeat:
            return True
    for size in (2, 3, 4):
        if len(words) < size * max_ngram_repeat:
            continue
        counts: dict[tuple[str, ...], int] = {}
        for index in range(len(words) - size + 1):
            gram = tuple(words[index : index + size])
            counts[gram] = counts.get(gram, 0) + 1
            if counts[gram] >= max_ngram_repeat:
                return True
    return False


def is_blocklisted(text: str) -> bool:
    normalized = _normalize(text)
    return any(phrase and phrase in normalized for phrase in _BLOCKLIST_NORMALIZED)


def repetition_cut(words: list[str], max_word_repeat: int = 5, max_ngram_repeat: int = 3) -> int | None:
    """Index where a degenerate repetition starts, or None.

    Partial hypotheses are allowed to be wrong, but they must never show the
    user thirty repetitions of the same phrase: that reads as a broken product.
    """
    normalized = [normalize_word(word) for word in words]
    normalized = [word for word in normalized if word]
    if len(normalized) < 4:
        return None
    run = 1
    for index in range(1, len(normalized)):
        run = run + 1 if normalized[index] == normalized[index - 1] else 1
        if run >= max_word_repeat:
            return max(0, index - run + 1)
    for size in (2, 3, 4):
        counts: dict[tuple[str, ...], int] = {}
        for index in range(len(normalized) - size + 1):
            gram = tuple(normalized[index : index + size])
            counts[gram] = counts.get(gram, 0) + 1
            if counts[gram] >= max_ngram_repeat:
                return max(0, index - size * (max_ngram_repeat - 1))
    return None


def normalize_word(word: str) -> str:
    cleaned = "".join(
        ch for ch in unicodedata.normalize("NFKD", word or "") if not unicodedata.combining(ch)
    )
    return "".join(ch for ch in cleaned.lower() if ch.isalnum())


def is_hallucination(
    text: str,
    *,
    avg_logprob: float | None,
    no_speech_prob: float | None,
    duration: float,
) -> bool:
    """Reject text that the model itself is not confident about."""
    cleaned = clean_text(text)
    if is_empty(cleaned):
        return True
    if is_blocklisted(cleaned):
        return True
    if has_repetition(cleaned):
        return True
    if (
        no_speech_prob is not None
        and no_speech_prob > 0.6
        and (avg_logprob is None or avg_logprob < -1.0)
    ):
        return True
    # A very short segment with terrible confidence is almost always noise.
    if duration < 0.6 and avg_logprob is not None and avg_logprob < -1.2:
        return True
    return False
