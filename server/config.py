"""Runtime configuration, all overridable through ``WG_*`` environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields

_PREFIX = "WG_"


def _env(name: str, default):
    raw = os.getenv(_PREFIX + name.upper())
    if raw is None or raw == "":
        return default
    if isinstance(default, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(default, int) and not isinstance(default, bool):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


@dataclass
class Settings:
    # --- model -------------------------------------------------------------
    engine: str = "mlx"  # mlx | mlx-q4 | faster | whisper | mock
    partial_model: str | None = None
    final_model: str | None = None
    device: str = "auto"  # auto | mps | cuda | cpu
    compute_type: str = "int8"  # faster-whisper only
    # --- language ----------------------------------------------------------
    language: str = "auto"
    lang_lock_prob: float = 0.8
    lang_lock_n: int = 2
    lang_recheck_every: int = 4
    # --- streaming ---------------------------------------------------------
    sample_rate: int = 16000
    partial_interval_ms: int = 500
    partial_window_s: float = 12.0
    min_silence_ms: int = 400
    max_segment_ms: int = 20000
    preroll_ms: int = 200
    min_speech_ms: int = 250
    # --- vad ---------------------------------------------------------------
    vad: str = "silero"  # silero | energy | off
    vad_threshold: float = 0.5
    # --- prompting / keyterms ---------------------------------------------
    prompt_context_tokens: int = 160
    keyterm_tokens: int = 80
    keyterm_boost: bool = True
    keyterm_min_similarity: float = 0.82
    # --- revision ----------------------------------------------------------
    revision_window: int = 1
    revision_max_age_ms: int = 15000
    revision_min_word_change: float = 0.08
    revision_budget_rtf: float = 0.75
    revision_min_interval_s: float = 8.0
    # --- server ------------------------------------------------------------
    max_sessions: int = 2
    stats_every: int = 4
    static_dir: str = "static"
    log_level: str = "info"

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        values = {}
        for item in fields(cls):
            if item.name in overrides:
                continue
            values[item.name] = _env(item.name, item.default)
        values.update(overrides)
        return cls(**values)

    # -- helpers -----------------------------------------------------------
    def models(self, engine: str | None = None) -> tuple[str, str]:
        """Return ``(partial_model, final_model)`` for this engine."""
        engine = engine or self.engine
        if engine == "mlx":
            partial = self.partial_model or "mlx-community/whisper-small-mlx"
            final = self.final_model or "mlx-community/whisper-large-v3-turbo"
        elif engine == "mlx-q4":
            partial = self.partial_model or "mlx-community/whisper-small-mlx-q4"
            final = self.final_model or "mlx-community/whisper-large-v3-turbo-q4"
        elif engine == "faster":
            partial = self.partial_model or "large-v3-turbo"
            final = self.final_model or "large-v3-turbo"
        elif engine == "whisper":
            partial = self.partial_model or "turbo"
            final = self.final_model or "turbo"
        else:
            partial = self.partial_model or "mock"
            final = self.final_model or "mock"
        return partial, final

    @property
    def partial_interval_samples(self) -> int:
        return int(self.sample_rate * self.partial_interval_ms / 1000)

    @property
    def min_silence_samples(self) -> int:
        return int(self.sample_rate * self.min_silence_ms / 1000)

    @property
    def max_segment_samples(self) -> int:
        return int(self.sample_rate * self.max_segment_ms / 1000)

    @property
    def preroll_samples(self) -> int:
        return int(self.sample_rate * self.preroll_ms / 1000)

    @property
    def min_speech_samples(self) -> int:
        return int(self.sample_rate * self.min_speech_ms / 1000)

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if torch.backends.mps.is_available():
                return "mps"
        except Exception:  # pragma: no cover - torch always present in practice
            pass
        return "cpu"

    def describe(self) -> dict[str, object]:
        partial, final = self.models()
        return {
            "engine": self.engine,
            "partial_model": partial,
            "final_model": final,
            "device": self.resolved_device(),
            "language": self.language,
            "partial_interval_ms": self.partial_interval_ms,
            "min_silence_ms": self.min_silence_ms,
            "max_segment_ms": self.max_segment_ms,
            "vad": self.vad,
            "keyterm_boost": self.keyterm_boost,
        }
