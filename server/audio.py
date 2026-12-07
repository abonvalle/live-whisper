"""PCM handling: decoding, resampling, framing and the rolling audio buffer.

Everything downstream of this module works on ``float32`` mono samples at the
session sample rate (16 kHz). No ffmpeg call is involved in the streaming path.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass

import numpy as np

DEFAULT_SAMPLE_RATE = 16000


def decode_pcm(data: bytes, fmt: str = "pcm_s16le") -> np.ndarray:
    """Decode a binary WebSocket frame into float32 mono samples in [-1, 1]."""
    fmt = (fmt or "pcm_s16le").lower()
    if fmt in ("pcm_s16le", "s16le", "int16"):
        return (np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0)
    if fmt in ("pcm_f32le", "f32le", "float32"):
        return np.frombuffer(data, dtype="<f4").astype(np.float32)
    raise ValueError(f"Unsupported PCM format: {fmt!r}")


def resample_to(samples: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    from scipy.signal import resample_poly

    divisor = int(np.gcd(int(sr_in), int(sr_out)))
    return resample_poly(samples, int(sr_out) // divisor, int(sr_in) // divisor).astype(
        np.float32
    )


class StreamingResampler:
    """Chunk-wise resampler that keeps a small overlap so boundaries stay clean.

    Output length is tracked against the exact rational sample count
    (``floor(input * sr_out / sr_in)``), so a long session cannot drift.
    """

    def __init__(self, sr_in: int, sr_out: int, overlap: int = 96):
        self.sr_in = sr_in
        self.sr_out = sr_out
        self.overlap = overlap if sr_in != sr_out else 0
        self._tail = np.zeros(0, np.float32)
        self._input_samples = 0
        self._output_samples = 0

    def process(self, chunk: np.ndarray) -> np.ndarray:
        if self.sr_in == self.sr_out:
            return chunk.astype(np.float32, copy=False)
        if chunk.size == 0:
            return chunk.astype(np.float32, copy=False)

        tail_size = int(self._tail.size)
        buffered = np.concatenate([self._tail, chunk]) if tail_size else chunk
        out = resample_to(buffered, self.sr_in, self.sr_out)
        if tail_size:
            skip = int(round(tail_size * self.sr_out / self.sr_in))
            out = out[skip:]

        self._input_samples += int(chunk.size)
        target = (self._input_samples * self.sr_out) // self.sr_in
        needed = target - self._output_samples
        if needed <= 0:
            out = out[:0]
        elif out.size < needed:
            out = np.pad(out, (0, needed - out.size))
        else:
            out = out[:needed]
        self._output_samples = target

        if self.overlap and buffered.size > self.overlap:
            self._tail = buffered[-self.overlap :].copy()
        else:
            self._tail = np.zeros(0, np.float32)
        return out


def rms(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def load_audio_file(path: str, target_sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
    """Load any container ffmpeg knows about, mono at ``target_sr``.

    soundfile handles wav/flac/ogg natively; anything else (webm/opus, mp3, m4a)
    goes through ffmpeg into raw f32le, which avoids a second decode step.
    """
    try:
        import soundfile as sf

        data, sr = sf.read(path, dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        return resample_to(mono, int(sr), target_sr)
    except Exception:
        pass

    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                path,
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "-ac",
                "1",
                "-ar",
                str(target_sr),
                "-",
            ],
            capture_output=True,
            check=True,
        )
    except FileNotFoundError as exc:  # pragma: no cover - env dependent
        raise RuntimeError("ffmpeg is required to decode this audio format") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError(f"ffmpeg failed: {detail[-1] if detail else 'unknown error'}") from exc
    return np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32)


@dataclass
class RingBuffer:
    """Contiguous float32 buffer addressed by absolute sample index.

    Absolute indices survive trimming, so segment start offsets stay valid for
    the whole session (timestamps are session-relative, which is what the UI
    needs for word highlighting).
    """

    sample_rate: int = DEFAULT_SAMPLE_RATE
    max_seconds: float = 120.0

    def __post_init__(self) -> None:
        self._data = np.zeros(0, np.float32)
        self._base = 0

    @property
    def base(self) -> int:
        return self._base

    @property
    def end(self) -> int:
        return self._base + int(self._data.size)

    def __len__(self) -> int:
        return int(self._data.size)

    def append(self, samples: np.ndarray) -> None:
        if samples.size == 0:
            return
        self._data = np.concatenate([self._data, samples.astype(np.float32, copy=False)])
        limit = int(self.max_seconds * self.sample_rate)
        if self._data.size > limit:
            drop = self._data.size - limit
            self._data = self._data[drop:]
            self._base += drop

    def get(self, start: int, end: int | None = None) -> np.ndarray:
        end = self.end if end is None else end
        start = max(start, self._base)
        end = min(end, self.end)
        if end <= start:
            return np.zeros(0, np.float32)
        return self._data[start - self._base : end - self._base]

    def drop_before(self, index: int) -> None:
        index = max(index, self._base)
        drop = min(index - self._base, self._data.size)
        if drop > 0:
            self._data = self._data[drop:]
            self._base += drop

    # -- time helpers ------------------------------------------------------
    def sample(self, seconds: float) -> int:
        return self._base + int(round(seconds * self.sample_rate))

    def seconds(self, index: int) -> float:
        return index / self.sample_rate
