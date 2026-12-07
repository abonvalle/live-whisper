from __future__ import annotations

import numpy as np

from server.vad import EnergyVad, speech_spans

FRAME = 512


def test_energy_vad_separates_speech_from_silence(energy_vad):
    silence = np.zeros(FRAME, np.float32)
    for _ in range(10):
        assert energy_vad.process(silence) < 0.2
    speech = np.random.default_rng(0).normal(0, 0.2, FRAME).astype(np.float32)
    for _ in range(5):
        energy_vad.process(speech)
    assert energy_vad.process(speech) > 0.5


def test_energy_vad_reset(energy_vad):
    energy_vad.process(np.full(FRAME, 0.5, np.float32))
    energy_vad.reset()
    assert energy_vad.process(np.zeros(FRAME, np.float32)) == 0.0


def test_silero_detects_speech_in_sample(silero, speech_audio):
    spans = speech_spans(speech_audio, silero, threshold=0.5, min_silence_ms=200)
    assert spans, "expected at least one speech span"
    covered = sum(end - start for start, end in spans) / 16000
    # The sample is continuous speech: the VAD must find most of it.
    assert covered > 6.0


def test_silero_ignores_digital_silence(silero):
    silence = np.zeros(16000 * 2, np.float32)
    assert speech_spans(silence, silero, threshold=0.5) == []


def test_silero_reset_clears_state(silero, speech_audio):
    first = speech_spans(speech_audio[:16000 * 2], silero, threshold=0.5)
    silero.reset()
    second = speech_spans(speech_audio[:16000 * 2], silero, threshold=0.5)
    assert first == second
