from __future__ import annotations

from server.language import LanguageState, LanguageTracker


def test_explicit_language_is_locked_from_the_start():
    tracker = LanguageTracker("fr")
    assert tracker.state is LanguageState.LOCKED
    assert tracker.current() == "fr"
    assert not tracker.needs_detection()


def test_auto_needs_detection():
    tracker = LanguageTracker("auto")
    assert tracker.state is LanguageState.UNKNOWN
    assert tracker.current() is None
    assert tracker.needs_detection()


def test_candidate_then_locked_after_two_agreeing_detections():
    tracker = LanguageTracker("auto", lock_prob=0.8, lock_n=2)
    assert tracker.observe("fr", 0.95) == "candidate"
    assert tracker.state is LanguageState.CANDIDATE
    assert tracker.current() == "fr"
    # A candidate is still confirmed at the next segment boundary.
    assert tracker.needs_detection()
    assert tracker.observe("fr", 0.97) == "locked"
    assert tracker.state is LanguageState.LOCKED


def test_disagreeing_detection_switches_candidate():
    tracker = LanguageTracker("auto", lock_prob=0.8, lock_n=2)
    tracker.observe("fr", 0.9)
    tracker.observe("en", 0.4)  # not confident enough: ignored
    assert tracker.language == "fr"
    tracker.observe("en", 0.95)  # confident: new candidate
    assert tracker.language == "en"
    assert tracker.state is LanguageState.CANDIDATE


def test_locked_language_only_switches_on_clear_failure():
    tracker = LanguageTracker("fr")
    assert not tracker.consider_switch("en", 0.95, avg_logprob=-0.2)
    assert tracker.language == "fr"
    assert not tracker.consider_switch("en", 0.5, avg_logprob=-2.0)
    assert tracker.consider_switch("en", 0.95, avg_logprob=-1.4)
    assert tracker.language == "en"


def test_recheck_cadence_when_locked():
    tracker = LanguageTracker("auto", lock_prob=0.8, lock_n=1, recheck_every=2)
    tracker.observe("fr", 0.9)
    assert tracker.state is LanguageState.LOCKED
    assert not tracker.needs_detection()
    tracker.on_segment_final()
    assert not tracker.needs_detection()
    tracker.on_segment_final()
    assert tracker.needs_detection()


def test_describe_shape():
    described = LanguageTracker("auto").describe()
    assert set(described) == {"state", "lang", "prob"}
    assert described["state"] == "unknown"
