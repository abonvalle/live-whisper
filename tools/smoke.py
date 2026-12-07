"""import-and-run smoke test used during development."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server.config import Settings
from server.engine import EnginePair
from server.engine.base import MockEngine
from server.streaming import StreamingSession


def drive(session, chunk_samples=1600, total=5.0):
    messages = []
    total_samples = int(total * session.sample_rate)
    engine = MockEngine()
    for offset in range(0, total_samples, chunk_samples):
        chunk = np.zeros(min(chunk_samples, total_samples - offset), np.float32)
        messages += session.push_audio(chunk)
        while (job := session.next_job()) is not None:
            result, detection = session.run(job)
            messages += session.apply(job, result, detection)
    messages += session.request_flush()
    while (job := session.next_job()) is not None:
        result, detection = session.run(job)
        messages += session.apply(job, result, detection)
    return messages


def main():
    settings = Settings(engine="mock", vad="off", partial_interval_ms=400)
    engines = EnginePair(MockEngine(), MockEngine(), MockEngine())
    session = StreamingSession(settings, engines, language="fr")
    messages = drive(session)
    for message in messages:
        kind = message["type"]
        if kind == "partial":
            print(f"partial seg={message['seg']} stable={message['stable']} {message['text']!r}")
        elif kind == "final":
            print(f"FINAL   seg={message['seg']} {message['text']!r}")
        elif kind in ("vad", "stats", "language", "revision"):
            print(f"{kind}: {message}")
    print(session.summary())


if __name__ == "__main__":
    main()
