"""Replay an audio file through the *live* streaming pipeline.

    python tools/replay.py sample/audio.wav --speed 4
    python tools/replay.py sample/audio.wav --engine mlx --language fr --speed 1
    python tools/replay.py sample/audio.wav --no-realtime --print-partials

This is the tuning harness: it drives the same StreamingSession the WebSocket
uses, prints what the UI would show, and reports WER plus the latency metrics
that matter (first partial, final latency, real-time factor).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server.audio import load_audio_file  # noqa: E402
from server.config import Settings  # noqa: E402
from server.engine import build_pair  # noqa: E402
from server.streaming import StreamingSession  # noqa: E402
from tools.metrics import wer  # noqa: E402

RESET = "\r\033[K"
DIM = "\033[2m"
BOLD = "\033[1m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
CYAN = "\033[36m"
END = "\033[0m"


class Printer:
    def __init__(self, show_partials: bool, tty: bool):
        self.show_partials = show_partials
        self.tty = tty
        self.segments: dict[int, str] = {}

    def __call__(self, message: dict) -> None:
        kind = message.get("type")
        if kind == "partial":
            text = message["text"]
            stable = message["stable"]
            words = text.split()
            head, tail = " ".join(words[:stable]), " ".join(words[stable:])
            self.segments[message["seg"]] = text
            if not self.show_partials:
                return
            line = f"{DIM}[{message['seg']}]{END} {BOLD}{head}{END} {DIM}{tail}{END}"
            print((RESET + line) if self.tty else line, end="" if self.tty else "\n", flush=True)
        elif kind == "final":
            text = message["text"]
            self.segments[message["seg"]] = text
            if not text:
                print(f"{RESET}{DIM}[{message['seg']}] (discarded){END}", flush=True)
                return
            prefix = RESET if self.tty else ""
            print(f"{prefix}{GREEN}✓ [{message['seg']}]{END} {text}", flush=True)
        elif kind == "revision":
            self.segments[message["seg"]] = message["text"]
            print(
                f"{YELLOW}↻ [{message['seg']}] {message['reason']}{END} {message['text']}",
                flush=True,
            )
        elif kind == "language":
            print(
                f"{CYAN}lang{END} {message['state']} {message['lang']} "
                f"({message['prob']:.2f})",
                flush=True,
            )
        elif kind == "error":
            print(f"error: {message['message']}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav")
    parser.add_argument("--engine", default=None, help="mlx | mlx-q4 | faster | whisper | mock")
    parser.add_argument("--language", default=None, help="auto | fr | en | ...")
    parser.add_argument("--speed", type=float, default=0.0, help="0 = as fast as possible")
    parser.add_argument("--no-realtime", action="store_true", help="alias for --speed 0")
    parser.add_argument("--chunk-ms", type=int, default=100)
    parser.add_argument("--partial-interval-ms", type=int, default=None)
    parser.add_argument("--min-silence-ms", type=int, default=None)
    parser.add_argument("--vad", default=None, choices=["silero", "energy", "off"])
    parser.add_argument("--keyterms", default="")
    parser.add_argument("--no-keyterm-boost", action="store_true")
    parser.add_argument("--print-partials", action="store_true")
    parser.add_argument("--min-partial-latency", action="store_true", help="only print finals")
    args = parser.parse_args()

    overrides: dict = {}
    if args.engine:
        overrides["engine"] = args.engine
    if args.language:
        overrides["language"] = args.language
    if args.vad:
        overrides["vad"] = args.vad
    if args.partial_interval_ms:
        overrides["partial_interval_ms"] = args.partial_interval_ms
    if args.min_silence_ms:
        overrides["min_silence_ms"] = args.min_silence_ms
    settings = Settings.from_env(**overrides)

    keyterms = [term.strip() for term in args.keyterms.split(",") if term.strip()]
    audio = load_audio_file(args.wav, settings.sample_rate)
    reference = ""
    txt_path = os.path.splitext(args.wav)[0] + ".txt"
    if os.path.exists(txt_path):
        with open(txt_path, encoding="utf-8") as handle:
            reference = handle.read().strip()

    print(
        f"{DIM}engine={settings.engine} models={settings.models()} "
        f"language={settings.language} audio={len(audio)/settings.sample_rate:.2f}s{END}"
    )
    engines = build_pair(settings)
    session = StreamingSession(
        settings,
        engines,
        language=settings.language,
        keyterms=keyterms,
        keyterm_boost=not args.no_keyterm_boost,
        partial_interval_ms=args.partial_interval_ms,
        min_silence_ms=args.min_silence_ms,
    )

    show_partials = args.print_partials or (sys.stdout.isatty() and not args.min_partial_latency)
    printer = Printer(show_partials=show_partials, tty=sys.stdout.isatty())

    chunk = int(settings.sample_rate * args.chunk_ms / 1000)
    speed = 0.0 if args.no_realtime else args.speed
    started = time.perf_counter()
    audio_clock = 0.0

    for offset in range(0, len(audio), chunk):
        if speed > 0:
            target = offset / settings.sample_rate / speed
            delay = target - (time.perf_counter() - started)
            if delay > 0:
                time.sleep(delay)
        piece = audio[offset : offset + chunk]
        audio_clock += len(piece) / settings.sample_rate
        for message in session.push_audio(piece):
            printer(message)
        while (job := session.next_job()) is not None:
            result, detection = session.run(job)
            for message in session.apply(job, result, detection):
                printer(message)

    for message in session.request_flush():
        printer(message)
    while (job := session.next_job()) is not None:
        result, detection = session.run(job)
        for message in session.apply(job, result, detection):
            printer(message)

    summary = session.summary()
    if sys.stdout.isatty():
        print(RESET, end="")
    print()
    print(f"{BOLD}transcript{END}: {summary['text']}")
    if reference:
        print(f"{BOLD}reference {END}: {reference}")
        print(f"{BOLD}WER       {END}: {wer(reference, summary['text']):.3f}")
    print(
        f"{BOLD}metrics   {END}: segments={summary['segments']} finals={summary['finals']} "
        f"revisions={summary['revisions']} first_partial={summary['first_partial_ms']:.0f}ms "
        f"final_p50={summary['final_latency_p50_ms']:.0f}ms rtf={summary['rtf']:.3f} "
        f"language={summary['language']}"
    )
    wall = time.perf_counter() - started
    print(
        f"{BOLD}wall      {END}: {wall:.2f}s for {audio_clock:.2f}s audio "
        f"({wall/max(audio_clock,1e-6):.2f}x realtime)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
