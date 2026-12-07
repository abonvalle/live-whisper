from __future__ import annotations

from server.engine.base import Word, build_text
from server.keyterm import KeytermBooster, normalize, phonetic_key


def words(*surfaces: str) -> list[Word]:
    return [Word(surface, i * 0.5, (i + 1) * 0.5, 0.7) for i, surface in enumerate(surfaces)]


def test_normalize_strips_accents_and_case():
    assert normalize("Kubernetes,") == "kubernetes"
    assert normalize("ÉCOLE") == "ecole"


def test_phonetic_key_matches_near_homophones():
    assert phonetic_key("Macron")[:4] == phonetic_key("Macron")[:4]
    assert phonetic_key("cataliseurs") == phonetic_key("catalyseurs")


def test_prompt_includes_vocabulary_and_context():
    booster = KeytermBooster(["Kubernetes", "Gemma"], context_tokens=40, keyterm_tokens=20)
    prompt = booster.prompt("nous parlons de déploiement", language="fr")
    assert prompt.startswith("Vocabulaire : Kubernetes, Gemma.")
    assert prompt.endswith("nous parlons de déploiement")


def test_prompt_respects_token_budget():
    booster = KeytermBooster(["Terme"], context_tokens=10, keyterm_tokens=20)
    prompt = booster.prompt("mot " * 500, language="en")
    assert len(prompt) < 200


def test_prompt_is_none_without_context_or_terms():
    assert KeytermBooster([]).prompt("") is None


def test_corrects_exact_spelling_and_accents():
    booster = KeytermBooster(["Adèle", "catalyseurs"])
    fixed, changed = booster.correct(words("adele", "cataliseurs"))
    assert changed
    assert [w.w for w in fixed] == ["Adèle", "catalyseurs"]


def test_corrects_fuzzy_variant_with_low_confidence():
    booster = KeytermBooster(["Nietzsche"], min_similarity=0.7)
    fixed, changed = booster.correct([Word("Nietche", 0.0, 0.5, 0.4)])
    assert changed and fixed[0].w == "Nietzsche"


def test_leaves_confident_unrelated_words_alone():
    booster = KeytermBooster(["Kubernetes"])
    fixed, changed = booster.correct([Word("kubernets", 0.0, 0.5, 0.97)])
    assert not changed and fixed[0].w == "kubernets"


def test_preserves_trailing_punctuation():
    booster = KeytermBooster(["Kubernetes"])
    fixed, _ = booster.correct(words("kubernetes,"))
    assert fixed[0].w == "Kubernetes,"


def test_disabled_booster_is_a_noop():
    booster = KeytermBooster(["Kubernetes"], enabled=False)
    fixed, changed = booster.correct(words("kubernets"))
    assert not changed and fixed[0].w == "kubernets"
    assert booster.prompt("context") == "context"


def test_correct_text_without_words():
    booster = KeytermBooster(["Kubernetes"])
    text, changed = booster.correct_text("nous deployons kubernetes sur gemma")
    assert changed and "Kubernetes" in text
    assert build_text(words("a", "b")) == "a b"
