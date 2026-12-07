"""Session-level language identification with hysteresis.

Whisper's language token is computed from a padded 30 s mel, so it is reliable
on a few seconds of speech and unstable on sub-second fragments. Locking the
language as soon as the evidence is good enough also avoids the classic
failure mode where ``language=None`` makes Whisper translate to English.
"""

from __future__ import annotations

from enum import Enum


class LanguageState(str, Enum):
    UNKNOWN = "unknown"
    CANDIDATE = "candidate"
    LOCKED = "locked"


class LanguageTracker:
    def __init__(
        self,
        requested: str = "auto",
        lock_prob: float = 0.8,
        lock_n: int = 2,
        recheck_every: int = 4,
    ):
        self.requested = (requested or "auto").lower()
        self.lock_prob = lock_prob
        self.lock_n = lock_n
        self.recheck_every = max(1, recheck_every)
        self.segments_seen = 0
        self.streak = 0
        if self.requested != "auto":
            self.state = LanguageState.LOCKED
            self.language: str | None = self.requested
            self.prob = 1.0
        else:
            self.state = LanguageState.UNKNOWN
            self.language = None
            self.prob = 0.0

    # -- queries -----------------------------------------------------------
    def current(self) -> str | None:
        """Language to force into decodes, or None while still unknown."""
        return self.language if self.state is not LanguageState.UNKNOWN else None

    def needs_detection(self) -> bool:
        if self.state is LanguageState.LOCKED:
            return self.segments_seen % self.recheck_every == 0 and self.segments_seen > 0
        return True

    def prompt_key(self) -> str:
        return self.language or "auto"

    # -- updates -----------------------------------------------------------
    def observe(self, language: str | None, prob: float | None) -> str | None:
        """Feed a detection result. Returns an event name when the state changed."""
        if not language:
            return None
        prob = float(prob or 0.0)
        if self.state is LanguageState.LOCKED:
            # Detection alone never unlocks; see consider_switch().
            return None
        if self.state is LanguageState.UNKNOWN:
            self.language = language
            self.prob = prob
            self.streak = 1
            self.state = LanguageState.CANDIDATE
            if prob >= self.lock_prob and self.lock_n <= 1:
                self.state = LanguageState.LOCKED
                return "locked"
            return "candidate"
        # CANDIDATE
        if language == self.language:
            self.streak += 1
            self.prob = max(self.prob, prob)
            if self.streak >= self.lock_n and self.prob >= self.lock_prob:
                self.state = LanguageState.LOCKED
                return "locked"
            return "candidate"
        if prob >= self.lock_prob and prob > self.prob:
            self.language = language
            self.prob = prob
            self.streak = 1
            return "candidate"
        return None

    def consider_switch(self, language: str | None, prob: float | None, avg_logprob: float | None) -> bool:
        """Only switch a locked language when the current decode clearly failed."""
        if self.state is not LanguageState.LOCKED or not language:
            return False
        if language == self.language:
            return False
        if (prob or 0.0) < 0.9:
            return False
        if avg_logprob is not None and avg_logprob > -0.9:
            return False
        self.language = language
        self.prob = float(prob or 0.0)
        self.streak = self.lock_n
        return True

    def on_segment_final(self) -> None:
        self.segments_seen += 1

    def describe(self) -> dict:
        return {
            "state": self.state.value,
            "lang": self.language,
            "prob": round(self.prob, 3),
        }
