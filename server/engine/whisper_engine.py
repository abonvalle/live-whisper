"""openai-whisper engine: fallback that reuses the already-downloaded ``.pt``."""

from __future__ import annotations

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


class WhisperEngine(AsrEngine):
    name = "whisper"

    def __init__(self, model_name: str, device: str | None = None, download_root: str | None = None):
        import torch
        import whisper

        self.device = device or (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
        self.fp16 = self.device == "cuda"
        self.model_id = f"{model_name} ({self.device})"
        self.model = whisper.load_model(model_name, device=self.device, download_root=download_root)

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
        preset.pop("word_timestamps", None)
        options = {
            "language": language,
            "task": "transcribe",
            "initial_prompt": prompt or None,
            "verbose": None,
            "fp16": self.fp16,
            # Word surfaces are the streaming protocol; never decode without them.
            "word_timestamps": True,
            **preset,
        }
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        started = time.perf_counter()
        raw = self.model.transcribe(audio, **options)
        elapsed = (time.perf_counter() - started) * 1000.0

        words: list[Word] = []
        logprobs: list[float] = []
        no_speech: list[float] = []
        for segment in raw.get("segments") or []:
            logprobs.append(float(segment.get("avg_logprob") or 0.0))
            no_speech.append(float(segment.get("no_speech_prob") or 0.0))
            for word in segment.get("words") or []:
                surface = str(word.get("word", "")).strip()
                if not surface:
                    continue
                words.append(
                    Word(
                        surface,
                        float(word.get("start", 0.0)),
                        float(word.get("end", 0.0)),
                        word.get("probability"),
                    )
                )

        return DecodeResult(
            text=build_text(words) or str(raw.get("text", "")).strip(),
            words=words,
            language=raw.get("language") or language,
            avg_logprob=min(logprobs) if logprobs else None,
            no_speech_prob=max(no_speech) if no_speech else None,
            decode_ms=elapsed,
            audio_ms=len(audio) / 16000.0 * 1000.0,
        )

    def detect_language(self, audio: np.ndarray) -> tuple[str, float]:
        import whisper

        audio = whisper.pad_or_trim(np.ascontiguousarray(audio, dtype=np.float32))
        mel = whisper.log_mel_spectrogram(audio).to(self.model.device)
        _, probs = self.model.detect_language(mel)
        best = max(probs, key=probs.get)
        return str(best), float(probs[best])
