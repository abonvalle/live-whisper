from __future__ import annotations

import numpy as np
import pytest

from server.audio import (
    RingBuffer,
    StreamingResampler,
    decode_pcm,
    load_audio_file,
    resample_to,
    rms,
)


def test_decode_pcm_s16le_roundtrip():
    samples = np.array([0.0, 0.5, -0.5, 0.999], dtype=np.float32)
    raw = (samples * 32767).astype("<i2").tobytes()
    decoded = decode_pcm(raw, "pcm_s16le")
    assert decoded.dtype == np.float32
    np.testing.assert_allclose(decoded, samples, atol=1e-3)


def test_decode_pcm_float32():
    samples = np.array([0.25, -0.75], dtype="<f4")
    np.testing.assert_allclose(decode_pcm(samples.tobytes(), "pcm_f32le"), samples)


def test_decode_pcm_rejects_unknown_format():
    with pytest.raises(ValueError):
        decode_pcm(b"\x00\x00", "mp3")


def test_resample_48k_to_16k_keeps_duration():
    tone = np.sin(2 * np.pi * 440 * np.arange(48000) / 48000).astype(np.float32)
    out = resample_to(tone, 48000, 16000)
    assert abs(len(out) - 16000) <= 2
    assert out.dtype == np.float32


def test_streaming_resampler_is_continuous():
    rate_in, rate_out = 48000, 16000
    total = rate_in
    signal = np.sin(2 * np.pi * 220 * np.arange(total) / rate_in).astype(np.float32)
    resampler = StreamingResampler(rate_in, rate_out)
    pieces = [resampler.process(signal[i : i + 4800]) for i in range(0, total, 4800)]
    joined = np.concatenate(pieces)
    # One output sample per three input samples, with small filter edge effects.
    assert abs(len(joined) - total // 3) <= 8


def test_ring_buffer_absolute_indices_survive_trim():
    ring = RingBuffer(sample_rate=16000, max_seconds=1.0)
    ring.append(np.zeros(8000, np.float32))
    assert ring.base == 0 and ring.end == 8000
    ring.append(np.ones(12000, np.float32))
    # 16000 samples max -> the first 4000 were dropped.
    assert ring.base == 4000
    assert ring.end == 20000
    # Samples 4000..8000 are the zeros that are still in the ring, 8000+ are ones.
    assert ring.get(4000, 4004).tolist() == [0.0, 0.0, 0.0, 0.0]
    assert ring.get(8000, 8004).tolist() == [1.0, 1.0, 1.0, 1.0]
    assert ring.get(0, 4000).size == 0  # already dropped
    assert ring.seconds(16000) == 1.0


def test_ring_buffer_get_clamps():
    ring = RingBuffer(sample_rate=16000, max_seconds=10)
    ring.append(np.arange(100, dtype=np.float32))
    assert ring.get(-100, 50).size == 50
    assert ring.get(90, 1000).size == 10
    assert ring.get(200, 300).size == 0


def test_rms():
    assert rms(np.zeros(0, np.float32)) == 0.0
    np.testing.assert_allclose(rms(np.full(100, 0.5, np.float32)), 0.5, atol=1e-6)


def test_load_audio_file_resamples(speech_audio):
    assert speech_audio.dtype == np.float32
    assert speech_audio.ndim == 1
    assert len(speech_audio) / 16000 == pytest.approx(12.72, abs=0.1)
    assert np.max(np.abs(speech_audio)) <= 1.0
