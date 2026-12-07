"""Phase-0 benchmark: pick the engine/quantisation pair with numbers, not vibes.

    python tools/bench_engines.py                       # default matrix
    python tools/bench_engines.py --wav sample/audio.wav --windows 1.5 3 6

Reports, per engine and per window length, the wall-clock decode time and the
real-time factor. Whisper always pads to a 30s mel, so the decode cost is
roughly constant: what matters is how many ticks per second we can afford.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.metrics import wer  # noqa: E402


def load_audio(path: str, sample_rate: int = 16000) -> np.ndarray:
    import soundfile as sf

    data, sr = sf.read(path, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != sample_rate:
        from scipy.signal import resample_poly

        g = np.gcd(int(sr), sample_rate)
        data = resample_poly(data, sample_rate // g, sr // g).astype(np.float32)
    return data


def read_reference(wav_path: str) -> str:
    txt = os.path.splitext(wav_path)[0] + ".txt"
    if os.path.exists(txt):
        with open(txt, encoding="utf-8") as handle:
            return handle.read().strip()
    return ""


def engines(args) -> list[tuple[str, object]]:
    from server.engine import build_engine
    from server.config import Settings

    out = []
    for name in args.engines:
        settings = Settings(engine=name)
        try:
            out.append((name, build_engine(settings, mode="partial")))
        except Exception as exc:  # pragma: no cover - depends on the machine
            print(f"skip {name}: {exc}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", default="sample/audio.wav")
    parser.add_argument("--windows", type=float, nargs="+", default=[1.5, 3.0, 6.0, 12.0])
    parser.add_argument(
        "--engines",
        nargs="+",
        default=["mlx", "mlx-q4", "faster"],
    )
    parser.add_argument("--language", default="auto")
    args = parser.parse_args()

    audio = load_audio(args.wav)
    reference = read_reference(args.wav)
    print(f"audio: {args.wav}  {len(audio)/16000:.2f}s  reference: {reference[:70]!r}\n")

    header = f"{'engine':10s} {'window':>7s} {'decode_ms':>10s} {'rtf':>6s} {'wer':>6s}  text"
    print(header)
    print("-" * len(header))

    for name, engine in engines(args):
        language = None if args.language == "auto" else args.language
        for window in args.windows:
            clip = audio[: int(window * 16000)]
            engine.transcribe(clip, language=language, mode="partial")  # warmup
            timings = []
            text = ""
            for _ in range(3):
                started = time.perf_counter()
                result = engine.transcribe(clip, language=language, mode="partial")
                timings.append((time.perf_counter() - started) * 1000)
            text = result.text
            best = min(timings)
            print(
                f"{name:10s} {window:7.1f} {best:10.0f} {best/1000/window:6.2f} "
                f"{wer(reference, text) if reference else 0:6.2f}  {text[:48]!r}"
            )
        # Final-style pass: beams + word timestamps, the accuracy ceiling.
        started = time.perf_counter()
        result = engine.transcribe(audio, language=language, mode="final")
        elapsed = (time.perf_counter() - started) * 1000
        print(
            f"{name:10s} {'final':>7s} {elapsed:10.0f} {elapsed/1000/(len(audio)/16000):6.2f} "
            f"{wer(reference, result.text) if reference else 0:6.2f}  {result.text[:48]!r}"
        )
        print()


if __name__ == "__main__":
    main()
