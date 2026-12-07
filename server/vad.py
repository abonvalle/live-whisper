"""Voice activity detection.

Silero VAD runs through onnxruntime on 512-sample (32 ms) frames, with the
64-sample history context the v5/v6 models expect. A tiny energy detector is
kept as a dependency-free fallback (and for tests).
"""

from __future__ import annotations

import os
from typing import Protocol

import numpy as np

FRAME_SAMPLES_16K = 512  # 32 ms


class Vad(Protocol):
    frame_samples: int

    def process(self, frame: np.ndarray) -> float: ...

    def reset(self) -> None: ...


class AlwaysSpeechVad:
    """Used when VAD is disabled: the segmenter then cuts on max length only."""

    frame_samples = FRAME_SAMPLES_16K

    def process(self, frame: np.ndarray) -> float:
        return 1.0 if frame.size else 0.0

    def reset(self) -> None:
        pass


class EnergyVad:
    """RMS-based detector with an adaptive noise floor.

    Not as good as Silero on quiet speech, but it costs nothing and has no
    native dependency, which keeps the fallback path usable everywhere.
    """

    frame_samples = FRAME_SAMPLES_16K

    def __init__(self, sample_rate: int = 16000, factor: float = 3.0):
        self.sample_rate = sample_rate
        self.factor = factor
        self.reset()

    def reset(self) -> None:
        self._floor = 1e-4
        self._smooth = 0.0

    def process(self, frame: np.ndarray) -> float:
        if frame.size == 0:
            return 0.0
        level = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64)) + 1e-12))
        # Track the noise floor only while it looks like noise.
        if level < self._floor * self.factor:
            self._floor = 0.98 * self._floor + 0.02 * level
        self._floor = max(self._floor, 1e-6)
        ratio = level / self._floor
        prob = float(np.clip((ratio - self.factor) / (self.factor * 2.0), 0.0, 1.0))
        self._smooth = 0.6 * self._smooth + 0.4 * prob
        return self._smooth


class SileroVad:
    """Silero VAD v5/v6 (ONNX), 16 kHz, 32 ms frames."""

    frame_samples = FRAME_SAMPLES_16K
    context_samples = 64

    _session = None
    _session_path = None

    def __init__(self, sample_rate: int = 16000):
        if sample_rate != 16000:
            raise ValueError("SileroVad expects 16 kHz audio")
        self.sample_rate = sample_rate
        self._session = self._get_session()
        self.reset()

    @classmethod
    def _get_session(cls):
        if cls._session is not None:
            return cls._session
        import onnxruntime

        import silero_vad

        candidates = [
            os.path.join(os.path.dirname(silero_vad.__file__), "data", "silero_vad_16k_op15.onnx"),
            os.path.join(os.path.dirname(silero_vad.__file__), "data", "silero_vad.onnx"),
        ]
        path = next((p for p in candidates if os.path.exists(p)), None)
        if path is None:  # pragma: no cover - packaging issue
            raise RuntimeError("Silero VAD model not found; reinstall silero-vad")
        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        options.log_severity_level = 3
        cls._session = onnxruntime.InferenceSession(
            path, sess_options=options, providers=["CPUExecutionProvider"]
        )
        cls._session_path = path
        return cls._session

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self.context_samples), dtype=np.float32)

    def process(self, frame: np.ndarray) -> float:
        if frame.size != self.frame_samples:
            frame = np.pad(frame[: self.frame_samples], (0, max(0, self.frame_samples - frame.size)))
        x = np.concatenate([self._context, frame.reshape(1, -1).astype(np.float32)], axis=1)
        out, state = self._session.run(
            None,
            {
                "input": x,
                "state": self._state,
                "sr": np.array(self.sample_rate, dtype=np.int64),
            },
        )
        self._state = state
        self._context = x[:, -self.context_samples :]
        return float(out[0][0])


def build_vad(settings) -> Vad:
    kind = (settings.vad or "silero").lower()
    if kind == "off":
        return AlwaysSpeechVad()
    if kind == "energy":
        return EnergyVad(sample_rate=settings.sample_rate)
    try:
        return SileroVad(sample_rate=settings.sample_rate)
    except Exception as exc:  # pragma: no cover - depends on the wheel
        print(f"Silero VAD unavailable ({exc}); falling back to energy VAD")
        return EnergyVad(sample_rate=settings.sample_rate)


def speech_spans(
    samples: np.ndarray,
    vad: Vad,
    threshold: float = 0.5,
    sample_rate: int = 16000,
    min_speech_ms: int = 100,
    min_silence_ms: int = 200,
) -> list[tuple[int, int]]:
    """Offline helper: turn a waveform into ``(start, end)`` sample spans."""
    frame = vad.frame_samples
    min_speech = int(sample_rate * min_speech_ms / 1000)
    min_silence = int(sample_rate * min_silence_ms / 1000)
    spans: list[tuple[int, int]] = []
    start: int | None = None
    silent_run = 0
    for offset in range(0, len(samples) - frame + 1, frame):
        prob = vad.process(samples[offset : offset + frame])
        if prob >= threshold:
            if start is None:
                start = offset
            silent_run = 0
        elif start is not None:
            silent_run += frame
            if silent_run >= min_silence:
                end = offset - silent_run + frame
                if end - start >= min_speech:
                    spans.append((start, end))
                start = None
                silent_run = 0
    if start is not None and len(samples) - start >= min_speech:
        spans.append((start, len(samples)))
    return spans
