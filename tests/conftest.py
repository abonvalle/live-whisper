"""Test configuration: keep the suite fast and deterministic.

The environment is set before anything imports ``server.main`` (which reads the
settings at import time), so the tests run on the mock engine and a no-op VAD.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("WG_ENGINE", "mock")
os.environ.setdefault("WG_VAD", "off")
os.environ.setdefault("WG_LANGUAGE", "auto")
os.environ.setdefault("WG_PARTIAL_INTERVAL_MS", "200")
os.environ.setdefault("WG_MIN_SILENCE_MS", "200")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from server.config import Settings  # noqa: E402
from server.engine import EnginePair  # noqa: E402
from server.engine.base import MockEngine  # noqa: E402
from server.streaming import StreamingSession  # noqa: E402
from server.vad import EnergyVad, SileroVad  # noqa: E402


@pytest.fixture
def settings() -> Settings:
    return Settings(
        engine="mock",
        vad="off",
        language="auto",
        partial_interval_ms=200,
        min_silence_ms=200,
        partial_window_s=12.0,
    )


@pytest.fixture
def engines() -> EnginePair:
    engine = MockEngine()
    return EnginePair(partial=engine, final=engine, detector=engine)


@pytest.fixture
def session(settings, engines) -> StreamingSession:
    return StreamingSession(settings, engines, language="fr")


class Driver:
    """Feeds audio into a session and runs every scheduled job, like the server."""

    def __init__(self, session: StreamingSession):
        self.session = session
        self.messages: list[dict] = []

    def push(self, samples: np.ndarray, chunk: int = 1600) -> list[dict]:
        new: list[dict] = []
        for offset in range(0, len(samples), chunk):
            new += self.session.push_audio(samples[offset : offset + chunk])
            new += self._drain_jobs()
        self.messages += new
        return new

    def _drain_jobs(self) -> list[dict]:
        out: list[dict] = []
        while (job := self.session.next_job()) is not None:
            result, detection = self.session.run(job)
            out += self.session.apply(job, result, detection)
        return out

    def flush(self) -> list[dict]:
        out = self.session.request_flush()
        out += self._drain_jobs()
        self.messages += out
        return out

    def audio(self, seconds: float, level: float = 0.02) -> None:
        samples = int(seconds * self.session.sample_rate)
        self.push(np.full(samples, level, dtype=np.float32))

    def of_type(self, kind: str) -> list[dict]:
        return [message for message in self.messages if message["type"] == kind]


@pytest.fixture
def driver(session):
    return Driver(session)


@pytest.fixture(scope="session")
def speech_audio() -> np.ndarray:
    from server.audio import load_audio_file

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sample", "audio.wav")
    if not os.path.exists(path):
        pytest.skip("sample/audio.wav missing")
    return load_audio_file(path)


@pytest.fixture(scope="session")
def silero() -> SileroVad:
    try:
        return SileroVad()
    except Exception as exc:  # pragma: no cover - depends on the wheel
        pytest.skip(f"silero unavailable: {exc}")


@pytest.fixture
def energy_vad() -> EnergyVad:
    return EnergyVad()
