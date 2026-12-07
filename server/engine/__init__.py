"""Engine registry: one model per (engine, model id) for the whole process."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Literal

from ..config import Settings
from .base import AsrEngine, MockEngine

_ENGINES: dict[tuple[str, str], AsrEngine] = {}
_LOCK = threading.Lock()


def _create(engine_name: str, model_id: str, settings: Settings) -> AsrEngine:
    if engine_name in ("mlx", "mlx-q4"):
        from .mlx_engine import MlxEngine

        return MlxEngine(model_id, fp16=True)
    if engine_name == "faster":
        from .faster_engine import FasterEngine

        return FasterEngine(
            model_id,
            compute_type=settings.compute_type,
            device="cpu",  # CTranslate2 has no Metal backend; int8 CPU is the fast path
        )
    if engine_name == "whisper":
        from .whisper_engine import WhisperEngine

        device = settings.resolved_device()
        return WhisperEngine(
            model_id,
            device=device,
            download_root=os.getenv("WHISPER_DOWNLOAD_ROOT") or None,
        )
    return MockEngine()


def build_engine(settings: Settings, mode: Literal["partial", "final"] = "partial") -> AsrEngine:
    """Return the shared engine instance for this configuration."""
    engine_name = (settings.engine or "mlx").lower()
    partial_model, final_model = settings.models(engine_name)
    model_id = final_model if mode == "final" else partial_model
    key = (engine_name, model_id)
    with _LOCK:
        engine = _ENGINES.get(key)
        if engine is None:
            engine = _create(engine_name, model_id, settings)
            _ENGINES[key] = engine
        return engine


@dataclass
class EnginePair:
    partial: AsrEngine
    final: AsrEngine
    detector: AsrEngine

    @property
    def label(self) -> str:
        return self.final.model_id

    def warmup(self) -> None:
        self.partial.warmup()
        if self.final is not self.partial:
            self.final.warmup()


def build_pair(settings: Settings) -> EnginePair:
    partial = build_engine(settings, "partial")
    final = build_engine(settings, "final")
    return EnginePair(partial=partial, final=final, detector=partial)
