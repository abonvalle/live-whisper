"""Scoring helpers shared by the benchmark and the evaluation harness."""

from __future__ import annotations

import re
import unicodedata

_PUNCT = re.compile(r"[^\w\s']", re.UNICODE)
_SPACES = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation/accents and collapse whitespace for WER."""
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = _PUNCT.sub(" ", text.lower().replace("’", "'"))
    return _SPACES.sub(" ", text).strip()


def words(text: str) -> list[str]:
    normalized = normalize_text(text)
    return normalized.split() if normalized else []


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate with the standard Levenshtein alignment (insertions count)."""
    ref, hyp = words(reference), words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    # Classic DP over word sequences.
    prev = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, start=1):
        cur = [i]
        for j, hyp_word in enumerate(hyp, start=1):
            cur.append(
                min(
                    prev[j] + 1,  # deletion
                    cur[j - 1] + 1,  # insertion
                    prev[j - 1] + (ref_word != hyp_word),  # substitution
                )
            )
        prev = cur
    return prev[-1] / len(ref)


def keyterm_wer(reference: str, hypothesis: str, keyterms: list[str]) -> float:
    """WER restricted to the sentences/positions that contain a keyterm.

    Cheap approximation: keep only reference words that belong to a keyterm's
    neighbourhood, and score the hypothesis against that filtered reference,
    counting spurious keyterm-like words as errors.
    """
    if not keyterms:
        return 0.0
    ref_words = words(reference)
    hyp_words = words(hypothesis)
    targets = {normalize_text(term) for term in keyterms}
    hits = sum(1 for word in hyp_words if word in targets)
    expected = sum(1 for word in ref_words if word in targets)
    if expected == 0:
        return 0.0
    missing = max(0, expected - hits)
    spurious = max(0, hits - expected)
    return (missing + spurious) / expected


class LatencyStats:
    """Track the timings that matter for a streaming UI."""

    def __init__(self) -> None:
        self.first_partial_ms: float | None = None
        self.final_latency_ms: list[float] = []
        self.partial_ms: list[float] = []
        self.decode_ms: list[float] = []
        self.revisions = 0

    def add_partial(self, audio_clock_ms: float, decode_ms: float) -> None:
        if self.first_partial_ms is None:
            self.first_partial_ms = audio_clock_ms
        self.partial_ms.append(audio_clock_ms)
        self.decode_ms.append(decode_ms)

    def add_final(self, latency_ms: float, decode_ms: float) -> None:
        self.final_latency_ms.append(latency_ms)
        self.decode_ms.append(decode_ms)

    @staticmethod
    def _pct(values: list[float], q: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
        return ordered[index]

    def summary(self) -> dict[str, float | int]:
        return {
            "first_partial_ms": round(self.first_partial_ms or 0.0, 1),
            "partial_p50_ms": round(self._pct(self.partial_ms, 0.5), 1),
            "partial_p90_ms": round(self._pct(self.partial_ms, 0.9), 1),
            "final_p50_ms": round(self._pct(self.final_latency_ms, 0.5), 1),
            "final_p90_ms": round(self._pct(self.final_latency_ms, 0.9), 1),
            "decode_p50_ms": round(self._pct(self.decode_ms, 0.5), 1),
            "decode_p90_ms": round(self._pct(self.decode_ms, 0.9), 1),
            "revisions": self.revisions,
            "partials": len(self.partial_ms),
            "finals": len(self.final_latency_ms),
        }
