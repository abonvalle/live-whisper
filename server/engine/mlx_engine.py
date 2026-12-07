"""MLX Whisper engine: the fast path on Apple Silicon.

Three choices matter for streaming latency here:

* ``sample_len`` is capped from the audio duration. Whisper otherwise spends
  its whole 224-token budget repeating itself on short fragments, which is both
  wrong and ~3x slower than a bounded decode.
* the mel is always padded to the model's 30 s context. Truncating the encoder
  to the real audio length looks tempting (3x less encoder work) but the model
  was only ever trained on a 1500-position encoder output: truncated inputs
  reliably degrade into repetition loops. Verified by A/B on this machine.
* word timestamps are optional. The DTW alignment is a second decoder pass and
  roughly doubles the cost; partials do not need it (LocalAgreement only
  compares word surfaces), so they get timestamps interpolated between the
  first and last timestamp token instead.

A smaller model is the honest way to buy partial-decode speed, which is why the
registry defaults partials to ``whisper-small`` and finals to ``turbo``.
"""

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

# Punctuation handling, matching ``mlx_whisper.timing.merge_punctuations``.
_PREPENDED = "\"'“¿([{-"
_APPENDED = "\"'.。,，!！?？:：”)]}、"


def _merge_punctuation(words: list[str]) -> list[str]:
    """Attach free-standing punctuation to the word it belongs to."""
    kept = [word for word in words if word.strip()]
    i = len(kept) - 2
    j = len(kept) - 1
    while i >= 0:
        previous, following = kept[i], kept[j]
        if previous.startswith(" ") and previous.strip() in _PREPENDED:
            kept[j] = previous + following
            kept[i] = ""
        else:
            j = i
        i -= 1

    i = 0
    j = 1
    while j < len(kept):
        previous, following = kept[i], kept[j]
        if not previous.endswith(" ") and following in _APPENDED:
            kept[i] = previous + following
            kept[j] = ""
        else:
            i = j
        j += 1
    return [word for word in kept if word.strip()]


class MlxEngine(AsrEngine):
    name = "mlx"

    def __init__(self, repo: str, fp16: bool = True):
        self.model_id = repo
        self.repo = repo
        self.fp16 = fp16

    # ------------------------------------------------------------------
    # model helpers
    # ------------------------------------------------------------------
    def _model(self):
        import mlx.core as mx
        from mlx_whisper.transcribe import ModelHolder

        return ModelHolder.get_model(self.repo, mx.float16 if self.fp16 else mx.float32)

    # ------------------------------------------------------------------
    # transcription
    # ------------------------------------------------------------------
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
        import mlx.core as mx
        from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
        from mlx_whisper.decoding import DecodingOptions, decode as decode_mel
        from mlx_whisper.timing import add_word_timestamps
        from mlx_whisper.tokenizer import get_tokenizer

        started = time.perf_counter()
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        duration = len(audio) / 16000.0
        if duration <= 0.05 or float(np.max(np.abs(audio), initial=0.0)) < 1e-4:
            return DecodeResult(
                text="",
                language=language,
                decode_ms=(time.perf_counter() - started) * 1000.0,
                audio_ms=duration * 1000.0,
            )

        preset = dict(PARTIAL_PRESET if mode == "partial" else FINAL_PRESET)
        preset.pop("beam_size", None)  # not implemented in mlx-whisper
        preset.pop("patience", None)
        preset.pop("condition_on_previous_text", None)
        word_timestamps = bool(align and preset.pop("word_timestamps", True))
        temperatures = preset.pop("temperature", 0.0)
        if isinstance(temperatures, (int, float)):
            temperatures = (float(temperatures),)
        compression_ratio_threshold = preset.pop("compression_ratio_threshold", None)
        logprob_threshold = preset.pop("logprob_threshold", None)
        no_speech_threshold = preset.pop("no_speech_threshold", None)
        # ~10 tokens per audio second leaves room for timestamps without letting
        # a confused decoder run to Whisper's 224-token limit.
        sample_len = int(min(224, max(48, (duration + 1.5) * 10)))
        best_of = 5 if mode == "final" else None

        model = self._model()
        dtype = mx.float16 if self.fp16 else mx.float32
        mel = log_mel_spectrogram(audio, n_mels=model.dims.n_mels, padding=N_SAMPLES)
        mel = pad_or_trim(mel, N_FRAMES, axis=-2).astype(dtype)
        tokenizer = get_tokenizer(
            model.is_multilingual,
            num_languages=model.num_languages,
            language=language,
            task="transcribe",
        )
        prompt_tokens = tokenizer.encode(" " + prompt.strip()) if prompt else None

        result = None
        for temperature in temperatures:
            options = DecodingOptions(
                task="transcribe",
                language=language,
                temperature=float(temperature),
                sample_len=sample_len,
                best_of=best_of if temperature > 0 else None,
                prompt=prompt_tokens,
                without_timestamps=False,
                fp16=self.fp16,
            )
            result = decode_mel(model, mel, options)
            if mode == "partial":
                break
            failed = (
                compression_ratio_threshold is not None
                and result.compression_ratio > compression_ratio_threshold
            ) or (logprob_threshold is not None and result.avg_logprob < logprob_threshold)
            silent = (
                no_speech_threshold is not None
                and result.no_speech_prob > no_speech_threshold
                and (logprob_threshold is None or result.avg_logprob <= logprob_threshold)
            )
            if silent or not failed:
                break

        words: list[Word] = []
        if result is not None and result.tokens:
            if word_timestamps:
                segment = {
                    "seek": 0,
                    "start": 0.0,
                    "end": duration,
                    "text": result.text,
                    "tokens": list(result.tokens),
                    "temperature": result.temperature,
                    "avg_logprob": result.avg_logprob,
                    "compression_ratio": result.compression_ratio,
                    "no_speech_prob": result.no_speech_prob,
                    "words": [],
                }
                add_word_timestamps(
                    segments=[segment],
                    model=model,
                    tokenizer=tokenizer,
                    mel=mel,
                    num_frames=N_FRAMES,
                    last_speech_timestamp=0.0,
                )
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
            else:
                words = self._words_without_alignment(result, tokenizer, duration)

        elapsed = (time.perf_counter() - started) * 1000.0
        probability = None
        distribution = getattr(result, "language_probs", None) if result else None
        if isinstance(distribution, dict) and distribution:
            probability = float(max(distribution.values()))
        return DecodeResult(
            text=build_text(words) or (result.text.strip() if result else ""),
            words=words,
            language=(result.language if result else None) or language,
            language_probability=probability,
            avg_logprob=float(result.avg_logprob) if result else None,
            no_speech_prob=float(result.no_speech_prob) if result else None,
            decode_ms=elapsed,
            audio_ms=duration * 1000.0,
        )

    @staticmethod
    def _words_without_alignment(result, tokenizer, duration: float) -> list[Word]:
        """Split decoded tokens into words and interpolate their times.

        The timestamps emitted by the decoder still delimit the actual speech,
        so words are spread over ``[first_ts, last_ts]`` instead of the whole
        window (which may contain silence).
        """
        text_tokens = [token for token in result.tokens if token < tokenizer.eot]
        if not text_tokens:
            return []
        surfaces = _merge_punctuation(tokenizer.split_to_word_tokens(text_tokens)[0])
        if not surfaces:
            return []

        marks = [
            (token - tokenizer.timestamp_begin) * 0.02
            for token in result.tokens
            if token >= tokenizer.timestamp_begin
        ]
        start = 0.0
        end = duration
        if marks:
            start = max(0.0, min(marks))
            end = min(duration, max(marks))
            if end - start < 0.15:
                start, end = 0.0, duration
        step = (end - start) / len(surfaces)
        return [
            Word(surface.strip(), start + index * step, start + (index + 1) * step)
            for index, surface in enumerate(surfaces)
        ]

    # ------------------------------------------------------------------
    # language detection
    # ------------------------------------------------------------------
    def detect_language(self, audio: np.ndarray) -> tuple[str, float]:
        import mlx.core as mx
        from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
        from mlx_whisper.decoding import detect_language

        dtype = mx.float16 if self.fp16 else mx.float32
        model = self._model()
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        mel = log_mel_spectrogram(audio, n_mels=model.dims.n_mels, padding=N_SAMPLES)
        mel = pad_or_trim(mel, N_FRAMES, axis=-2).astype(dtype)
        _, probs = detect_language(model, mel)
        distribution = probs[0] if isinstance(probs, list) else probs
        best = max(distribution, key=distribution.get)
        return str(best), float(distribution[best])
