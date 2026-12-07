"""faster-whisper (CTranslate2) engine: the portable path."""

from __future__ import annotations

import inspect
import time

import numpy as np

from .base import (
    FINAL_PRESET,
    PARTIAL_PRESET,
    AsrEngine,
    DecodeResult,
    Word,
    build_text,
)


class FasterEngine(AsrEngine):
    name = "faster"

    def __init__(self, model: str, compute_type: str = "int8", device: str = "cpu"):
        from faster_whisper import WhisperModel

        self.model_id = model
        self.model = WhisperModel(model, device=device, compute_type=compute_type)
        self.supports_hotwords = "hotwords" in inspect.signature(
            self.model.transcribe
        ).parameters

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
        preset = dict(PARTIAL_PRESET if mode == "partial" else FINAL_PRESET)
        preset["log_prob_threshold"] = preset.pop("logprob_threshold", None)
        preset.pop("word_timestamps", None)
        options = {
            "language": language,
            "task": "transcribe",
            "initial_prompt": prompt or None,
            "vad_filter": False,
            "without_timestamps": False,
            # Word surfaces are the streaming protocol; never decode without them.
            "word_timestamps": True,
            **preset,
        }
        if self.supports_hotwords and hotwords:
            options["hotwords"] = ", ".join(hotwords)

        audio = np.ascontiguousarray(audio, dtype=np.float32)
        started = time.perf_counter()
        segments, info = self.model.transcribe(audio, **options)
        words: list[Word] = []
        logprobs: list[float] = []
        no_speech: list[float] = []
        for segment in segments:
            if segment.avg_logprob is not None:
                logprobs.append(float(segment.avg_logprob))
            if segment.no_speech_prob is not None:
                no_speech.append(float(segment.no_speech_prob))
            for word in segment.words or []:
                surface = (word.word or "").strip()
                if not surface:
                    continue
                words.append(Word(surface, float(word.start), float(word.end), word.probability))
        elapsed = (time.perf_counter() - started) * 1000.0

        return DecodeResult(
            text=build_text(words),
            words=words,
            language=getattr(info, "language", None) or language,
            language_probability=getattr(info, "language_probability", None),
            avg_logprob=min(logprobs) if logprobs else None,
            no_speech_prob=max(no_speech) if no_speech else None,
            decode_ms=elapsed,
            audio_ms=len(audio) / 16000.0 * 1000.0,
        )

    def detect_language(self, audio: np.ndarray) -> tuple[str, float]:
        language, probability, _ = self.model.detect_language(
            np.ascontiguousarray(audio, dtype=np.float32), vad_filter=False
        )
        return str(language), float(probability)
