"""Streaming transcription state machine.

The session owns the audio ring buffer, VAD-driven segmentation, the
LocalAgreement-2 commit rule, the accuracy pass and the replay/revision pass.
It is deliberately synchronous and pull-based:

    msgs = session.push_audio(pcm)
    while (job := session.next_job()) is not None:
        result, detection = session.run(job)      # expensive, off-thread
        msgs += session.apply(job, result, detection)

That shape makes it testable without a socket and lets the server enforce
single-flight decoding with latest-wins semantics.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Literal

import numpy as np

from . import filters, protocol
from .audio import RingBuffer, rms
from .config import Settings
from .engine import EnginePair
from .engine.base import DecodeResult, Word, build_text
from .keyterm import KeytermBooster, normalize
from .language import LanguageState, LanguageTracker
from .vad import build_vad

JobKind = Literal["detect", "partial", "final", "revision"]


@dataclass
class DecodeJob:
    kind: JobKind
    seg: int
    audio: np.ndarray
    mode: Literal["partial", "final"] = "partial"
    language: str | None = None
    prompt: str | None = None
    hotwords: list[str] = field(default_factory=list)
    window_start: float = 0.0
    detect: bool = False
    detect_audio: np.ndarray | None = None
    reason: str = ""
    target_index: int | None = None


@dataclass
class SegmentState:
    index: int
    audio_start: int  # absolute sample of the first decoded sample (incl. pre-roll)
    speech_start: int  # absolute sample of the first speech frame
    end: int  # absolute sample of the last speech frame
    window_start: int = 0  # absolute sample of the *partial* decode window
    committed: list[Word] = field(default_factory=list)
    hyp: list[Word] = field(default_factory=list)
    text: str = ""
    words: list[Word] = field(default_factory=list)
    stable: int = 0
    rev: int = 0
    last_decode_end: int = 0
    closed: bool = False
    finalized: bool = False
    detect_done: bool = False
    language: str | None = None
    prompt: str | None = None
    closed_at: float = 0.0  # wall clock (monotonic) when the segment closed

    def __post_init__(self) -> None:
        if not self.window_start:
            self.window_start = self.audio_start


@dataclass
class SegmentRecord:
    index: int
    start: int
    end: int
    text: str
    words: list[Word]
    language: str | None
    prompt: str | None
    rev: int = 0
    revised: bool = False
    force_revision: bool = False
    revision_reason: str = "context"


def _common_prefix(previous: list[Word], current: list[Word]) -> list[Word]:
    """Longest common prefix of two hypotheses (LocalAgreement-2 building block)."""
    prefix: list[Word] = []
    for left, right in zip(previous, current):
        if normalize(left.w) != normalize(right.w):
            break
        prefix.append(right)
    return prefix


def word_diff_ratio(before: str, after: str) -> float:
    """0.0 = identical, 1.0 = completely different (word-level)."""
    left = [normalize(token) for token in before.split() if normalize(token)]
    right = [normalize(token) for token in after.split() if normalize(token)]
    if not left and not right:
        return 0.0
    if not left or not right:
        return 1.0
    return 1.0 - SequenceMatcher(None, left, right).ratio()


class StreamingSession:
    def __init__(
        self,
        settings: Settings,
        engines: EnginePair,
        *,
        language: str | None = None,
        keyterms: list[str] | None = None,
        keyterm_boost: bool | None = None,
        sample_rate: int | None = None,
        partial_interval_ms: int | None = None,
        min_silence_ms: int | None = None,
    ):
        self.settings = settings
        self.engines = engines
        self.sample_rate = int(sample_rate or settings.sample_rate)
        if self.sample_rate != 16000:
            raise ValueError("streaming sessions require 16 kHz audio")

        self.ring = RingBuffer(self.sample_rate, max_seconds=180.0)
        self.vad = build_vad(settings)
        self.lang = LanguageTracker(
            language or settings.language,
            lock_prob=settings.lang_lock_prob,
            lock_n=settings.lang_lock_n,
            recheck_every=settings.lang_recheck_every,
        )
        self.boost = KeytermBooster(
            keyterms or [],
            min_similarity=settings.keyterm_min_similarity,
            enabled=settings.keyterm_boost if keyterm_boost is None else keyterm_boost,
            context_tokens=settings.prompt_context_tokens,
            keyterm_tokens=settings.keyterm_tokens,
        )
        self.partial_interval = int(
            self.sample_rate * (partial_interval_ms or settings.partial_interval_ms) / 1000
        )
        self.min_silence = int(
            self.sample_rate * (min_silence_ms or settings.min_silence_ms) / 1000
        )
        self.preroll = settings.preroll_samples
        self.min_speech = settings.min_speech_samples
        self.max_segment = settings.max_segment_samples
        self.partial_window = int(settings.partial_window_s * self.sample_rate)

        self.outbox: list[dict] = []
        self.segments: dict[int, SegmentState] = {}
        self.current: SegmentState | None = None
        self.history: deque[SegmentRecord] = deque(maxlen=8)
        self.next_index = 0
        self.prompts: dict[str, str] = {}
        self.closed = False
        self.finishing = False
        self.speaking = False

        self._vad_tail = np.zeros(0, np.float32)
        self._speech_frames = 0
        self._silence_frames = 0
        self._last_speech_end = 0
        self._last_vad_emit = -1.0
        self._stats_count = 0
        self._partials = 0
        self._decode_ms = 0.0
        self._last_revision_at = -1e9
        self._audio_ms = 0.0
        self._first_partial_ms: float | None = None
        self._final_latencies: list[float] = []
        self._revisions = 0

    # ------------------------------------------------------------------
    # audio ingress
    # ------------------------------------------------------------------
    def push_audio(self, samples: np.ndarray) -> list[dict]:
        if samples.size:
            samples = samples.astype(np.float32, copy=False)
            start_abs = self.ring.end
            self.ring.append(samples)
            self._feed_vad(samples, start_abs)
            self._maybe_soft_cut()
        return self._drain()

    def _feed_vad(self, samples: np.ndarray, start_abs: int) -> None:
        frame = self.vad.frame_samples
        buffered = np.concatenate([self._vad_tail, samples]) if self._vad_tail.size else samples
        buffer_abs = start_abs - int(self._vad_tail.size)
        usable = (buffered.size // frame) * frame
        self._vad_tail = buffered[usable:].copy()
        if usable == 0:
            return

        whole = buffered[:usable].reshape(-1, frame)
        probabilities = [self.vad.process(frame_samples) for frame_samples in whole]
        for index, prob in enumerate(probabilities):
            frame_start = buffer_abs + index * frame
            if prob >= self.settings.vad_threshold:
                self._speech_frames += 1
                self._silence_frames = 0
                self._last_speech_end = frame_start + frame
                if self.current is not None:
                    self.current.end = max(self.current.end, self._last_speech_end)
                if self.current is None and not self.closed and self._speech_frames >= 3:
                    self._open_segment(frame_start)
                if not self.speaking:
                    self.speaking = True
                    self.outbox.append(protocol.vad(True, rms(samples)))
                    self._last_vad_emit = self.ring.seconds(self.ring.end)
            else:
                self._silence_frames += 1
                self._speech_frames = 0
                if (
                    self.current is not None
                    and self._silence_frames * frame >= self.min_silence
                ):
                    self._close_current()

        now = self.ring.seconds(self.ring.end)
        if now - self._last_vad_emit >= 0.1:
            self._last_vad_emit = now
            self.outbox.append(protocol.vad(self.speaking, rms(samples)))

    def _open_segment(self, first_speech_frame: int) -> None:
        speech_start = max(self.ring.base, first_speech_frame - 2 * self.vad.frame_samples)
        audio_start = max(self.ring.base, speech_start - self.preroll)
        segment = SegmentState(
            index=self.next_index,
            audio_start=audio_start,
            speech_start=speech_start,
            end=max(self._last_speech_end, speech_start + self.vad.frame_samples),
        )
        self.next_index += 1
        self.segments[segment.index] = segment
        self.current = segment

    def _close_current(self, end: int | None = None) -> None:
        segment = self.current
        if segment is None:
            return
        self.current = None
        self.speaking = False
        segment.end = max(segment.speech_start, min(end or segment.end, self.ring.end))
        segment.closed = True
        segment.closed_at = time.monotonic()
        speech_samples = segment.end - segment.speech_start
        if speech_samples < self.min_speech and not segment.committed:
            # Keyboard clicks and door slams: clear any partial the UI showed.
            if segment.rev:
                self.outbox.append(
                    protocol.final(segment.index, segment.rev + 1, segment.language, "", [], 0.0)
                )
            self.segments.pop(segment.index, None)

    def _maybe_soft_cut(self) -> None:
        segment = self.current
        if segment is None or segment.end - segment.audio_start < self.max_segment:
            return
        # Cut at the quietest 100 ms inside the last 1.5 s instead of mid-word.
        window = int(1.5 * self.sample_rate)
        step = int(0.1 * self.sample_rate)
        start = max(segment.speech_start + self.min_speech, segment.end - window)
        best_level = None
        best_index = segment.end
        for offset in range(start, segment.end - step + 1, step):
            level = rms(self.ring.get(offset, offset + step))
            if best_level is None or level < best_level:
                best_level = level
                best_index = offset + step // 2
        self._close_current(end=best_index)

    def request_flush(self) -> list[dict]:
        if self.current is not None:
            self._close_current()
        return self._drain()

    def finish(self) -> list[dict]:
        self.closed = True
        # Once the user stops, the pending final is what they are waiting for;
        # an opportunistic re-decode would only delay `done`.
        self.finishing = True
        return self.request_flush()

    # ------------------------------------------------------------------
    # scheduling
    # ------------------------------------------------------------------
    def next_job(self) -> DecodeJob | None:
        # 1. Finals first: they free the UI and unlock the revision pass.
        for segment in sorted(self.segments.values(), key=lambda item: item.index):
            if segment.closed and not segment.finalized:
                return self._final_job(segment)

        # 2. Partials for the open segment. While the language is still
        #    unknown the decode runs with ``language=None`` (Whisper detects it
        #    inside the same encoder pass), so waiting for a separate detection
        #    job would only add latency to the first words.
        if self.current is not None and self._partial_ready(self.current):
            return self._partial_job(self.current)

        # 3. Language detection as a fallback (no partial due yet).
        if self.current is not None and self.lang.current() is None:
            segment = self.current
            if (
                not segment.detect_done
                and segment.end - segment.speech_start >= int(1.2 * self.sample_rate)
            ):
                return self._detect_job(segment)

        # 4. Replay/revision of already-final text, when nothing newer is waiting.
        return self._revision_job()

    def _partial_ready(self, segment: SegmentState) -> bool:
        if segment.end - segment.last_decode_end < self.partial_interval:
            return False
        window = min(segment.end, self.ring.end) - segment.window_start
        return window >= int(0.8 * self.sample_rate)

    def _context_prompt(self, language: str | None, extra: str = "") -> str | None:
        key = language or self.lang.prompt_key()
        context = self.prompts.get(key, "")
        if extra:
            context = f"{context} {extra}".strip()
        return self.boost.prompt(context, key if key != "auto" else None)

    def _hotwords(self) -> list[str]:
        return self.boost.keyterms if self.boost.active else []

    def _detect_job(self, segment: SegmentState) -> DecodeJob:
        lookback = int(30 * self.sample_rate)
        start = max(self.ring.base, self.ring.end - lookback)
        audio = self.ring.get(start, self.ring.end)
        return DecodeJob(
            kind="detect",
            seg=segment.index,
            audio=audio,
            window_start=self.ring.seconds(start),
        )

    def _partial_job(self, segment: SegmentState) -> DecodeJob:
        language = self.lang.current()
        start = max(segment.window_start, self.ring.base, segment.end - self.partial_window)
        audio = self.ring.get(start, segment.end)
        # After a trim the window starts mid-phrase, so the committed text is
        # the most useful context: it tells the decoder where it is.
        prompt = self._context_prompt(language, build_text(segment.committed))
        return DecodeJob(
            kind="partial",
            seg=segment.index,
            audio=audio,
            mode="partial",
            language=language,
            prompt=prompt,
            hotwords=self._hotwords(),
            window_start=self.ring.seconds(start),
        )

    def _final_job(self, segment: SegmentState) -> DecodeJob:
        language = self.lang.current()
        start = max(segment.audio_start, self.ring.base)
        audio = self.ring.get(start, segment.end)
        detect = self.lang.needs_detection()
        lookback = int(30 * self.sample_rate)
        detect_start = max(self.ring.base, self.ring.end - lookback)
        return DecodeJob(
            kind="final",
            seg=segment.index,
            audio=audio,
            mode="final",
            language=language,
            prompt=self._context_prompt(language),
            hotwords=self._hotwords(),
            window_start=self.ring.seconds(start),
            detect=detect,
            detect_audio=self.ring.get(detect_start, self.ring.end) if detect else None,
        )

    def _revision_job(self) -> DecodeJob | None:
        if self.finishing or self.current is not None or len(self.history) < 2:
            return None
        previous = self.history[-2]
        following = self.history[-1]
        if previous.revised:
            return None
        now = self.ring.seconds(self.ring.end)
        if now - self._last_revision_at < self.settings.revision_min_interval_s:
            return None
        if (now - self.ring.seconds(previous.end)) * 1000 > self.settings.revision_max_age_ms:
            previous.revised = True
            return None
        # Revisions are an accuracy bonus, never a reason to fall behind live
        # audio: skip when decoding already consumes most of the stream budget.
        stream_ms = self.ring.seconds(self.ring.end) * 1000.0
        if stream_ms and self._decode_ms > self.settings.revision_budget_rtf * stream_ms:
            return None
        start = max(previous.start, self.ring.base)
        if start >= previous.end:
            previous.revised = True
            return None
        # A couple of seconds of the following utterance is enough context for
        # the boundary word; decoding the whole next segment doubles the cost
        # for no measurable gain.
        context = int(2.0 * self.sample_rate)
        end = min(self.ring.end, following.end, previous.end + context)
        audio = self.ring.get(start, end)
        language = previous.language or self.lang.current()
        return DecodeJob(
            kind="revision",
            seg=previous.index,
            audio=audio,
            mode="final",
            language=language,
            prompt=previous.prompt,
            hotwords=self._hotwords(),
            window_start=self.ring.seconds(start),
            reason=previous.revision_reason,
            target_index=previous.index,
        )

    # ------------------------------------------------------------------
    # decode execution (called on the decode thread)
    # ------------------------------------------------------------------
    def run(self, job: DecodeJob) -> tuple[DecodeResult | None, tuple[str, float] | None]:
        """Expensive part: safe to call on a worker thread (no session mutation)."""
        if job.kind == "detect":
            return None, self.engines.detector.detect_language(job.audio)
        engine = self.engines.final if job.mode == "final" else self.engines.partial
        result = engine.transcribe(
            job.audio,
            language=job.language,
            prompt=job.prompt,
            hotwords=job.hotwords,
            mode=job.mode,
            time_offset=job.window_start,
            # DTW alignment is a second decoder pass. Finals get interpolated
            # timestamps (Monotonic word order is enough for the UI); only the
            # revision pass pays for exact alignment.
            align=job.kind == "revision",
        )
        result.shifted(job.window_start)
        detection = None
        if job.detect and job.detect_audio is not None:
            detection = self.engines.detector.detect_language(job.detect_audio)
        return result, detection

    # ------------------------------------------------------------------
    # result ingestion
    # ------------------------------------------------------------------
    def apply(
        self,
        job: DecodeJob,
        result: DecodeResult | None,
        detection: tuple[str, float] | None = None,
    ) -> list[dict]:
        if result is not None:
            self._decode_ms += result.decode_ms
            self._audio_ms += result.audio_ms
        if job.kind == "detect":
            self._apply_detection(job.seg, detection)
        elif job.kind == "partial":
            self._apply_partial(job, result)
        elif job.kind == "final":
            self._apply_final(job, result, detection)
        elif job.kind == "revision":
            self._apply_revision(job, result)
        return self._drain()

    def _apply_detection(self, seg_index: int, detection: tuple[str, float] | None) -> None:
        if not detection:
            return
        language, prob = detection
        event = self.lang.observe(language, prob)
        segment = self.segments.get(seg_index) or self.current
        if segment is not None:
            segment.detect_done = True
        if self.lang.current():
            self.outbox.append(
                protocol.language_event(
                    self.lang.state.value,
                    self.lang.language,
                    self.lang.prob,
                    seg_index,
                    changed=event is not None,
                )
            )

    def _apply_partial(self, job: DecodeJob, result: DecodeResult | None) -> None:
        segment = self.segments.get(job.seg)
        if segment is None or result is None:
            return
        decoded_end = int(round(job.window_start * self.sample_rate)) + int(job.audio.size)
        segment.last_decode_end = max(segment.last_decode_end, decoded_end)
        segment.language = result.language or job.language or segment.language
        # A partial decoded with ``language=None`` also carries a detection in
        # the same pass; use it instead of making the first word wait for a
        # dedicated detection job.
        if self.lang.state is LanguageState.UNKNOWN and result.language:
            # mlx-whisper detects the language inside the first decode but does
            # not expose the probability; use a conservative candidate score so
            # only a dedicated detection can lock it.
            probability = result.language_probability
            event = self.lang.observe(
                result.language, 0.6 if probability is None else probability
            )
            if event is not None:
                self.outbox.append(
                    protocol.language_event(
                        self.lang.state.value,
                        self.lang.language,
                        self.lang.prob,
                        segment.index,
                        changed=True,
                    )
                )

        decoded = [word for word in result.words if word.w.strip()]
        tail = self._uncommitted(segment, decoded)
        cut = filters.repetition_cut([word.w for word in tail])
        if cut is not None:
            tail = tail[:cut]

        # Guard against garbage on cold starts: a weak hypothesis with nothing
        # committed yet is noise, and showing it costs trust for no benefit.
        if not segment.committed and result.avg_logprob is not None and result.avg_logprob < -1.2:
            return
        if not segment.committed and filters.is_empty(build_text(tail)):
            return

        common = _common_prefix(segment.hyp, tail)
        committed_now = common
        if committed_now and len(committed_now) >= len(tail):
            # The last word is still being spoken: keep it volatile.
            committed_now = committed_now[:-1]
        # Never promote a word the model itself is unsure about.
        while committed_now and committed_now[-1].p is not None and committed_now[-1].p < 0.45:
            committed_now = committed_now[:-1]
        if committed_now:
            segment.committed.extend(committed_now)
            segment.hyp = tail[len(committed_now) :]
            # Only trim when the window gets long: keeping the utterance start
            # in view is what stops the decoder from losing the thread.
            if segment.end - segment.window_start > self.partial_window:
                last_end = segment.committed[-1].e
                segment.window_start = max(
                    segment.audio_start,
                    self.ring.base,
                    # Generous margin: partial word times are interpolated.
                    int((last_end - 1.0) * self.sample_rate),
                )
        else:
            segment.hyp = tail

        words = segment.committed + segment.hyp
        segment.words = words
        segment.text = build_text(words)
        segment.stable = len(segment.committed)
        segment.rev += 1
        if self._first_partial_ms is None:
            self._first_partial_ms = self.ring.seconds(self.ring.end - segment.audio_start) * 1000
        self.outbox.append(
            protocol.partial(
                segment.index,
                segment.rev,
                segment.language or self.lang.current(),
                segment.text,
                segment.stable,
                words,
                self.ring.seconds(segment.end - segment.audio_start),
            )
        )
        self._partials += 1
        self._maybe_stats()

    def _uncommitted(self, segment: SegmentState, decoded: list[Word]) -> list[Word]:
        if not segment.committed:
            return decoded
        # The decode window keeps ~0.5 s of overlap before the commit boundary,
        # so the hypothesis starts by repeating words we already committed. Strip
        # the longest suffix of the committed text that matches the head of the
        # hypothesis. Word times are not used here: partial decodes interpolate
        # them, and dropping words by an approximate timestamp loses real audio.
        tail = decoded
        for size in range(min(len(segment.committed), len(tail)), 0, -1):
            suffix = [normalize(word.w) for word in segment.committed[-size:]]
            head = [normalize(word.w) for word in tail[:size]]
            if suffix == head:
                tail = tail[size:]
                break
        return tail

    def _apply_final(
        self,
        job: DecodeJob,
        result: DecodeResult | None,
        detection: tuple[str, float] | None,
    ) -> None:
        segment = self.segments.get(job.seg)
        if segment is None:
            return
        segment.finalized = True
        segment.language = (result.language if result else None) or job.language or segment.language

        words = list(result.words) if result else []
        words, corrected = self.boost.correct(words)
        text = build_text(words)
        duration = max(0.0, self.ring.seconds(segment.end) - job.window_start)

        discarded = False
        if not words or filters.is_hallucination(
            text,
            avg_logprob=result.avg_logprob if result else None,
            no_speech_prob=result.no_speech_prob if result else None,
            duration=duration,
        ):
            words, text, discarded = [], "", True

        segment.words = words
        segment.text = text
        segment.stable = len(words)
        segment.rev += 1
        self.outbox.append(
            protocol.final(
                segment.index,
                segment.rev,
                segment.language,
                text,
                words,
                duration,
                result.avg_logprob if result else None,
            )
        )
        self.lang.on_segment_final()

        switched = False
        if detection:
            language, prob = detection
            switched = self.lang.consider_switch(language, prob, result.avg_logprob if result else None)
            self._apply_detection(segment.index, detection)

        if text and not discarded:
            key = segment.language or self.lang.prompt_key()
            self.prompts[key] = f"{self.prompts.get(key, '')} {text}".strip()[-800:]
            record = SegmentRecord(
                index=segment.index,
                start=segment.audio_start,
                end=segment.end,
                text=text,
                words=words,
                language=segment.language,
                prompt=job.prompt,
                rev=segment.rev,
            )
            if switched:
                record.revised = False
                record.force_revision = True
                record.revision_reason = "language"
            self.history.append(record)
        if segment.closed_at:
            self._final_latencies.append((time.monotonic() - segment.closed_at) * 1000)
        self.segments.pop(segment.index, None)
        self._maybe_stats(force=True)

    def _apply_revision(self, job: DecodeJob, result: DecodeResult | None) -> None:
        record = next((item for item in self.history if item.index == job.target_index), None)
        if record is None:
            return
        record.revised = True
        self._last_revision_at = self.ring.seconds(self.ring.end)
        if result is None or not result.words:
            return
        start_seconds = self.ring.seconds(record.start)
        end_seconds = self.ring.seconds(record.end) + 0.25
        clipped = DecodeResult(
            words=[Word(word.w, word.s, word.e, word.p) for word in result.words],
            avg_logprob=result.avg_logprob,
            no_speech_prob=result.no_speech_prob,
        ).clipped(start_seconds, end_seconds)
        words, corrected = self.boost.correct(clipped.words)
        text = build_text(words)
        if not text or filters.is_hallucination(
            text,
            avg_logprob=result.avg_logprob,
            no_speech_prob=result.no_speech_prob,
            duration=end_seconds - start_seconds,
        ):
            return

        changed = word_diff_ratio(record.text, text)
        if not corrected and not record.force_revision and changed < self.settings.revision_min_word_change:
            return
        reason = "language" if record.revision_reason == "language" else "keyterm" if corrected else "context"
        record.text = text
        record.words = words
        record.rev += 1
        self._revisions += 1
        self.outbox.append(
            protocol.revision(record.index, record.rev, record.language, text, words, reason)
        )

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _drain(self) -> list[dict]:
        messages, self.outbox = self.outbox, []
        return messages

    def _maybe_stats(self, force: bool = False) -> None:
        self._stats_count += 1
        if not force and self._stats_count % max(1, self.settings.stats_every) != 0:
            return
        stream_ms = self.ring.seconds(self.ring.end) * 1000.0
        rtf = self._decode_ms / stream_ms if stream_ms else 0.0
        self.outbox.append(
            protocol.stats(
                {
                    "rtf": round(rtf, 3),
                    "decode_ms": round(self._decode_ms, 1),
                    "audio_ms": round(stream_ms, 1),
                    "partials": self._partials,
                    "revisions": self._revisions,
                    "language": self.lang.describe(),
                }
            )
        )

    def summary(self) -> dict:
        finals = [item for item in self.history]
        stream_ms = self.ring.seconds(self.ring.end) * 1000.0
        return {
            "finals": len(finals),
            "segments": self.next_index,
            "partials": self._partials,
            "revisions": self._revisions,
            "decode_ms": round(self._decode_ms, 1),
            "first_partial_ms": round(self._first_partial_ms or 0.0, 1),
            "final_latency_p50_ms": round(float(np.median(self._final_latencies)), 1)
            if self._final_latencies
            else 0.0,
            "rtf": round(self._decode_ms / stream_ms, 3) if stream_ms else 0.0,
            "language": self.lang.describe(),
            "text": " ".join(item.text for item in finals).strip(),
        }

    def set_keyterms(self, keyterms: list[str], enabled: bool | None = None) -> None:
        self.boost = KeytermBooster(
            keyterms,
            min_similarity=self.settings.keyterm_min_similarity,
            enabled=self.boost.enabled if enabled is None else enabled,
            context_tokens=self.settings.prompt_context_tokens,
            keyterm_tokens=self.settings.keyterm_tokens,
        )

    def set_language(self, language: str) -> None:
        self.lang = LanguageTracker(
            language,
            lock_prob=self.settings.lang_lock_prob,
            lock_n=self.settings.lang_lock_n,
            recheck_every=self.settings.lang_recheck_every,
        )
        if self.current is not None:
            self.current.detect_done = True
            self.current.last_decode_end = 0
