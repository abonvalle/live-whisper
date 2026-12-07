from __future__ import annotations

from server import filters


def test_clean_text_strips_edge_punctuation():
    assert filters.clean_text("  ... Bonjour !  ") == "Bonjour"
    assert filters.clean_text("« Salut »") == "Salut"


def test_empty_text_detection():
    assert filters.is_empty("...")
    assert filters.is_empty("")
    assert not filters.is_empty("ok")


def test_blocklisted_subtitle_credits():
    assert filters.is_blocklisted("Sous-titres réalisés par la communauté d'Amara.org")
    assert filters.is_blocklisted("Thanks for watching!")
    assert not filters.is_blocklisted("Merci beaucoup pour votre aide")


def test_repetition_detection():
    assert filters.has_repetition("nous " * 8)
    assert filters.has_repetition("les défis qui " * 3)
    assert not filters.has_repetition("une phrase parfaitement normale avec des mots variés")


def test_repetition_cut_finds_loop_start():
    words = "ceci est un test ceci est un test ceci est un test".split()
    cut = filters.repetition_cut(words)
    assert cut is not None and cut <= 4


def test_repetition_cut_ignores_normal_speech():
    words = "au lieu de fuir les défis qui nous effraient nous encourage à les affronter".split()
    assert filters.repetition_cut(words) is None


def test_hallucination_on_silence():
    assert filters.is_hallucination(
        "Merci d'avoir regardé cette vidéo",
        avg_logprob=-0.2,
        no_speech_prob=0.1,
        duration=2.0,
    )
    assert filters.is_hallucination("", avg_logprob=None, no_speech_prob=None, duration=1.0)
    assert filters.is_hallucination(
        "bla bla",
        avg_logprob=-1.5,
        no_speech_prob=0.9,
        duration=1.0,
    )


def test_hallucination_keeps_confident_speech():
    assert not filters.is_hallucination(
        "Nietzsche nous encourage à les affronter avec audace.",
        avg_logprob=-0.31,
        no_speech_prob=0.02,
        duration=3.4,
    )
