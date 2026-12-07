"""Engine-agnostic transcription interface."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

# Characters that must not be preceded by a space when rebuilding text.
_NO_SPACE_BEFORE = set(".,;:!?…)]}’\"»%")
_NO_SPACE_AFTER = set("('“‘«[-/")


@dataclass(slots=True)
class Word:
    w: str
    s: float
    e: float
    p: float | None = None

    def as_dict(self) -> dict:
        out = {"w": self.w, "s": round(self.s, 3), "e": round(self.e, 3)}
        if self.p is not None:
            out["p"] = round(float(self.p), 3)
        return out


@dataclass
class DecodeResult:
    text: str = ""
    words: list[Word] = field(default_factory=list)
    language: str | None = None
    language_probability: float | None = None
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    decode_ms: float = 0.0
    audio_ms: float = 0.0

    @property
    def duration(self) -> float:
        return (self.words[-1].e if self.words else 0.0)

    def shifted(self, offset: float) -> "DecodeResult":
        """Timestamps relative to the decoded window -> session-relative."""
        if offset:
            self.words = [Word(w.w, w.s + offset, w.e + offset, w.p) for w in self.words]
        return self

    def clipped(self, start: float, end: float) -> "DecodeResult":
        words = [w for w in self.words if w.e > start and w.s < end]
        if words:
            words[0].s = max(words[0].s, start)
            words[-1].e = min(words[-1].e, end)
        self.words = words
        self.text = build_text(words)
        return self


def build_text(words: list[Word]) -> str:
    """Join words with typography-aware spacing (no space before ``.,`` etc.)."""
    out = ""
    for word in words:
        surface = word.w.strip()
        if not surface:
            continue
        if not out:
            out = surface
        elif surface[0] in _NO_SPACE_BEFORE or out[-1] in _NO_SPACE_AFTER:
            out += surface
        else:
            out += " " + surface
    return out.strip()


PARTIAL_PRESET: dict = {
    "temperature": 0.0,
    "beam_size": 1,
    "condition_on_previous_text": False,
    # Partials only need words and their order; skipping DTW alignment roughly
    # halves the decode cost, and the stream re-decodes every few hundred ms.
    "word_timestamps": False,
    "compression_ratio_threshold": None,
    "logprob_threshold": None,
    "no_speech_threshold": None,
}

FINAL_PRESET: dict = {
    "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    "beam_size": 5,
    "patience": 1.0,
    "condition_on_previous_text": True,
    "word_timestamps": True,
    "compression_ratio_threshold": 2.4,
    "logprob_threshold": -1.0,
    "no_speech_threshold": 0.6,
}


class AsrEngine(ABC):
    name = "base"
    model_id = "base"
    supports_hotwords = False

    @abstractmethod
    def transcribe(
        self,
        audio: np.ndarray,
        *,
        language: str | None = None,
        prompt: str | None = None,
        hotwords: list[str] | None = None,
        mode: str = "partial",
        time_offset: float = 0.0,
        align: bool = True,
    ) -> DecodeResult:
        ...

    @abstractmethod
    def detect_language(self, audio: np.ndarray) -> tuple[str, float]:
        ...

    def warmup(self) -> None:
        """Optional: pay the first-call cost (model load / MLX compile)."""
        # Silence short-circuits every engine, so warm up with a quiet tone:
        # it still costs a real decode and therefore compiles the graph.
        timeline = np.arange(16000, dtype=np.float32) / 16000.0
        tone = (0.01 * np.sin(2 * np.pi * 220.0 * timeline)).astype(np.float32)
        try:
            self.transcribe(tone, language="en", mode="partial", align=False)
            self.detect_language(tone)
        except Exception as exc:  # pragma: no cover - warmup must never break startup
            print(f"warmup failed for {self.name}: {exc}")

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _timed(fn):
        started = time.perf_counter()
        result = fn()
        return result, (time.perf_counter() - started) * 1000.0


class MockEngine(AsrEngine):
    """Deterministic engine used by the tests and the offline replay tool.

    Emits one word per 350 ms of audio from a fixed sentence, so the streaming
    state machine can be exercised without a GPU or a model download.
    """

    name = "mock"
    model_id = "mock"
    SENTENCE = (
        "ceci est un test de transcription en direct avec des mots stables "
        "et une hypothèse volatile qui se corrige"
    ).split()
    WORD_SECONDS = 0.35

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        language: str | None = None,
        prompt: str | None = None,
        hotwords: list[str] | None = None,
        mode: str = "partial",
        time_offset: float = 0.0,
        align: bool = True,
    ) -> DecodeResult:
        started = time.perf_counter()
        duration = len(audio) / 16000.0
        first_index = max(0, int(round(time_offset / self.WORD_SECONDS)))
        count = int(duration / self.WORD_SECONDS)
        words = []
        for step in range(count):
            index = first_index + step
            start = index * self.WORD_SECONDS - time_offset
            words.append(
                Word(
                    self.SENTENCE[index % len(self.SENTENCE)],
                    max(0.0, start),
                    start + self.WORD_SECONDS,
                    0.9,
                )
            )
        return DecodeResult(
            text=build_text(words),
            words=words,
            language=language or "fr",
            language_probability=0.99,
            avg_logprob=-0.2,
            no_speech_prob=0.0,
            decode_ms=(time.perf_counter() - started) * 1000.0,
            audio_ms=duration * 1000.0,
        )

    def detect_language(self, audio: np.ndarray) -> tuple[str, float]:
        return "fr", 0.99
