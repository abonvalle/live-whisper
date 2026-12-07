"""Send an audio file to a running server over the streaming WebSocket.

    uvicorn app:app --port 5000
    python tools/ws_client.py sample/audio.wav --speed 1 --keyterms Gemma

This is the same protocol the browser uses (raw 16 kHz PCM frames), so it is the
closest thing to an end-to-end test without a microphone.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server.audio import load_audio_file  # noqa: E402
from tools.metrics import wer  # noqa: E402


async def run(args) -> int:
    import websockets

    audio = load_audio_file(args.wav, 16000)
    reference = ""
    txt = os.path.splitext(args.wav)[0] + ".txt"
    if os.path.exists(txt):
        with open(txt, encoding="utf-8") as handle:
            reference = handle.read().strip()

    chunk = int(16000 * args.chunk_ms / 1000)
    finals: list[str] = []
    state = {"partials": 0, "revisions": 0, "done": False, "first_word_ms": None}
    started = time.perf_counter()

    async with websockets.connect(args.url, max_size=None) as ws:
        await ws.send(
            json.dumps(
                {
                    "type": "start",
                    "language": args.language,
                    "sample_rate": 16000,
                    "format": "pcm_s16le",
                    "keyterms": [t for t in args.keyterms.split(",") if t],
                }
            )
        )
        ready = json.loads(await ws.recv())
        print(f"ready: {ready}")

        async def listen():
            async for raw in ws:
                message = json.loads(raw)
                kind = message["type"]
                if kind == "partial" and args.print_partials:
                    print(f"\rpartial [{message['seg']}] {message['text']}", end="", flush=True)
                elif kind == "final":
                    finals.append(message["text"])
                    print(f"final   [{message['seg']}] {message['text']}", flush=True)
                elif kind == "revision":
                    print(f"revised [{message['seg']}] ({message['reason']}) {message['text']}", flush=True)
                    if message["seg"] < len(finals):
                        finals[message["seg"]] = message["text"]
                    state["revisions"] += 1
                elif kind == "stats":
                    state["partials"] = message.get("partials", 0)
                elif kind == "language":
                    print(f"language: {message}", flush=True)
                elif kind == "error":
                    print(f"error: {message['message']}", flush=True)
                elif kind == "done":
                    print(f"done: {message}", flush=True)
                    state["done"] = True
                    return

        consumer = asyncio.create_task(listen())

        for offset in range(0, len(audio), chunk):
            if args.speed > 0:
                target = offset / 16000 / args.speed
                delay = target - (time.perf_counter() - started)
                if delay > 0:
                    await asyncio.sleep(delay)
            piece = (audio[offset : offset + chunk] * 32767).astype("<i2").tobytes()
            await ws.send(piece)

        await ws.send(json.dumps({"type": "stop"}))
        try:
            await asyncio.wait_for(consumer, timeout=args.timeout)
        except asyncio.TimeoutError:
            consumer.cancel()
            print("timeout waiting for done")

    transcript = " ".join(part for part in finals if part).strip()
    print(f"\ntranscript: {transcript}")
    if reference:
        print(f"reference : {reference}")
        print(f"WER       : {wer(reference, transcript):.3f}")
    print(
        f"wall: {time.perf_counter() - started:.2f}s for {len(audio)/16000:.2f}s audio, "
        f"revisions={state['revisions']}, done={state['done']}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("wav")
    parser.add_argument("--url", default="ws://127.0.0.1:5000/ws/stream")
    parser.add_argument("--language", default="auto")
    parser.add_argument("--keyterms", default="")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--chunk-ms", type=int, default=100)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--print-partials", action="store_true")
    args = parser.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
