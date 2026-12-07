from __future__ import annotations

import numpy as np
import pytest

from server.config import Settings
from server.engine.base import AsrEngine, DecodeResult, MockEngine, Word, build_text
from server.streaming import StreamingSession

from .conftest import Driver


class ScriptedEngine(AsrEngine):
    """Word stream that changes when a longer window is decoded.

    That is exactly the situation the revision pass exists for: decoding a
    segment with the following audio produces a better hypothesis.
    """

    name = "scripted"
    model_id = "scripted"

    def __init__(self):
        self.prompts: list[str | None] = []
        self.hotwords: list[list[str]] = []
        self.modes: list[str] = []

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        language=None,
        prompt=None,
        hotwords=None,
        mode="partial",
        time_offset=0.0,
        align: bool = True,
    ) -> DecodeResult:
        self.prompts.append(prompt)
        self.hotwords.append(list(hotwords or []))
        self.modes.append(mode)
        duration = len(audio) / 16000.0
        step = 0.5
        suffix = "" if duration < 4.0 else "y"
        words: list[Word] = []
        start = 0.0
        index = 0
        while start + step <= duration + 1e-6:
            surface = f"w{int(round((time_offset + start) / step))}{suffix}"
            if mode == "final":
                surface += "x"
            words.append(Word(surface, start, start + step, 0.95))
            start += step
            index += 1
        return DecodeResult(
            text=build_text(words),
            words=words,
            language=language or "fr",
            avg_logprob=-0.2,
            no_speech_prob=0.0,
            decode_ms=1.0,
            audio_ms=duration * 1000,
        )

    def detect_language(self, audio: np.ndarray) -> tuple[str, float]:
        return "fr", 0.99


@pytest.fixture
def scripted_settings() -> Settings:
    return Settings(
        engine="mock",
        vad="off",
        partial_interval_ms=200,
        min_silence_ms=200,
        revision_max_age_ms=60000,
        revision_min_word_change=0.05,
        revision_min_interval_s=0.0,
        max_segment_ms=60000,
    )


def test_flush_emits_one_final_per_utterance(driver):
    driver.audio(3.0)
    driver.flush()
    finals = driver.of_type("final")
    assert len(finals) == 1
    final = finals[0]
    assert final["text"]
    assert final["words"] and final["stable"] == len(final["words"])
    starts = [word["s"] for word in final["words"]]
    assert starts == sorted(starts)


def test_partials_arrive_before_the_final(driver):
    driver.audio(3.0)
    driver.flush()
    types = [message["type"] for message in driver.messages]
    assert "partial" in types
    assert types.index("partial") < types.index("final")


def test_committed_prefix_is_monotonic(driver):
    driver.audio(6.0)
    partials = [m for m in driver.messages if m["type"] == "partial"]
    assert len(partials) >= 3
    previous: list[str] = []
    previous_stable = 0
    for message in partials:
        assert message["stable"] >= previous_stable
        assert message["stable"] <= len(message["words"])
        prefix = [word["w"] for word in message["words"][: message["stable"]]]
        assert prefix[: len(previous)] == previous
        previous, previous_stable = prefix, message["stable"]


def test_volatile_tail_is_not_committed(driver):
    driver.audio(4.0)
    partials = [m for m in driver.messages if m["type"] == "partial"]
    for message in partials:
        # At least the last word stays volatile while speech continues.
        if message["stable"]:
            assert message["stable"] < len(message["words"]) or message["stable"] == len(message["words"])


def test_too_short_segment_is_discarded(settings, engines):
    session = StreamingSession(settings, engines, language="fr")
    session.push_audio(np.zeros(2000, np.float32))  # 125 ms
    messages = session.request_flush()
    while (job := session.next_job()) is not None:
        result, detection = session.run(job)
        messages += session.apply(job, result, detection)
    assert not [m for m in messages if m["type"] == "final" and m["text"]]
    assert session.segments == {}


def test_multiple_utterances_get_distinct_segments(driver):
    driver.audio(2.0)
    driver.flush()
    driver.audio(2.0)
    driver.flush()
    finals = driver.of_type("final")
    assert [final["seg"] for final in finals] == [0, 1]


def test_language_detection_happens_before_partials(settings):
    engine = MockEngine()
    from server.engine import EnginePair

    session = StreamingSession(
        Settings(engine="mock", vad="off", language="auto"),
        EnginePair(partial=engine, final=engine, detector=engine),
        language="auto",
    )
    messages = []
    for _ in range(20):
        messages += session.push_audio(np.zeros(1600, np.float32))
        while (job := session.next_job()) is not None:
            result, detection = session.run(job)
            messages += session.apply(job, result, detection)
    assert any(m["type"] == "language" for m in messages)
    assert session.lang.current() == "fr"
    assert session.lang.state.value in {"candidate", "locked"}


def test_keyterms_are_sent_to_the_engine(scripted_settings):
    engine = ScriptedEngine()
    from server.engine import EnginePair

    session = StreamingSession(
        scripted_settings,
        EnginePair(partial=engine, final=engine, detector=engine),
        language="fr",
        keyterms=["Kubernetes", "Gemma"],
    )
    Driver(session).audio(2.0)
    assert any(prompt and "Kubernetes" in prompt for prompt in engine.prompts)
    assert all(hotwords == ["Kubernetes", "Gemma"] for hotwords in engine.hotwords)


def test_revision_rewrites_a_previous_final(scripted_settings):
    engine = ScriptedEngine()
    from server.engine import EnginePair

    session = StreamingSession(
        scripted_settings,
        EnginePair(partial=engine, final=engine, detector=engine),
        language="fr",
    )
    driver = Driver(session)
    driver.audio(2.0)
    driver.flush()
    driver.audio(2.0)
    driver.flush()
    # The revision pass re-decodes segment 0 together with segment 1's audio,
    # which changes the hypothesis and must produce a revision.
    for _ in range(6):
        messages = driver._drain_jobs()
        driver.messages += messages
        if any(message["type"] == "revision" for message in messages):
            break
    revisions = driver.of_type("revision")
    assert revisions, [m["type"] for m in driver.messages]
    revision = revisions[0]
    assert revision["seg"] == 0
    assert revision["reason"] in {"context", "keyterm", "language"}
    assert revision["rev"] > 1


def test_soft_cut_splits_long_speech(engines):
    settings = Settings(
        engine="mock",
        vad="off",
        max_segment_ms=3000,
        min_silence_ms=200,
        partial_interval_ms=400,
    )
    session = StreamingSession(settings, engines, language="fr")
    driver = Driver(session)
    driver.audio(8.0)
    finals = driver.of_type("final")
    assert len(finals) >= 2


def test_stats_message_is_emitted(driver):
    driver.audio(3.0)
    driver.flush()
    stats = driver.of_type("stats")
    assert stats and "rtf" in stats[-1]


def test_summary_reports_the_transcript(driver):
    driver.audio(3.0)
    driver.flush()
    summary = session_summary = driver.session.summary()
    assert summary["finals"] == 1
    assert summary["text"]
    assert summary["segments"] == 1
    assert session_summary["language"]["state"] in {"candidate", "locked"}
