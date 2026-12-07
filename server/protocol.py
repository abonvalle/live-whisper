"""Wire protocol: typed client commands and server event builders."""

from __future__ import annotations

import json
from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from .engine.base import Word

PROTOCOL_VERSION = 2


# --------------------------------------------------------------------------
# client -> server
# --------------------------------------------------------------------------
class StartMessage(BaseModel):
    type: Literal["start"] = "start"
    language: str = "auto"
    sample_rate: int = 16000
    format: str = "pcm_s16le"
    keyterms: list[str] = Field(default_factory=list)
    keyterm_boost: bool = True
    partial_interval_ms: int | None = None
    min_silence_ms: int | None = None


class ConfigMessage(BaseModel):
    type: Literal["config"] = "config"
    language: str | None = None
    keyterms: list[str] | None = None
    keyterm_boost: bool | None = None
    partial_interval_ms: int | None = None
    min_silence_ms: int | None = None


class FlushMessage(BaseModel):
    type: Literal["flush"] = "flush"


class StopMessage(BaseModel):
    type: Literal["stop"] = "stop"


ClientMessage = Annotated[
    Union[StartMessage, ConfigMessage, FlushMessage, StopMessage],
    Field(discriminator="type"),
]
_ADAPTER = TypeAdapter(ClientMessage)


def parse_client_message(raw: str) -> ClientMessage:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise ValueError("expected a JSON object")
    try:
        return _ADAPTER.validate_python(payload)
    except ValidationError as exc:
        first = exc.errors()[0]
        location = ".".join(str(part) for part in first.get("loc", ()))
        raise ValueError(f"{location or 'message'}: {first.get('msg', 'invalid')}") from exc


def looks_like_legacy_mime(text: str) -> bool:
    """The v1 protocol started with a bare MIME type; detect it to explain."""
    stripped = (text or "").strip().lower()
    return stripped.startswith("audio/") and not stripped.startswith("{")


# --------------------------------------------------------------------------
# server -> client
# --------------------------------------------------------------------------
def _words(words: list[Word] | None) -> list[dict]:
    return [word.as_dict() for word in (words or [])]


def ready(*, engine: str, model: str, device: str, sample_rate: int, language: dict, settings: dict) -> dict:
    return {
        "type": "ready",
        "protocol": PROTOCOL_VERSION,
        "engine": engine,
        "model": model,
        "device": device,
        "sample_rate": sample_rate,
        "language": language,
        "settings": settings,
    }


def vad(speech: bool, level: float) -> dict:
    return {"type": "vad", "speech": speech, "level": round(float(level), 4)}


def language_event(state: str, lang: str | None, prob: float, seg: int | None = None, changed: bool = False) -> dict:
    return {
        "type": "language",
        "state": state,
        "lang": lang,
        "prob": round(float(prob), 3),
        "seg": seg,
        "changed": changed,
    }


def partial(seg: int, rev: int, lang: str | None, text: str, stable: int, words: list[Word], duration: float) -> dict:
    return {
        "type": "partial",
        "seg": seg,
        "rev": rev,
        "lang": lang,
        "text": text,
        "stable": stable,
        "words": _words(words),
        "duration": round(float(duration), 3),
    }


def final(
    seg: int,
    rev: int,
    lang: str | None,
    text: str,
    words: list[Word],
    duration: float,
    avg_logprob: float | None = None,
) -> dict:
    return {
        "type": "final",
        "seg": seg,
        "rev": rev,
        "lang": lang,
        "text": text,
        "stable": len(words),
        "words": _words(words),
        "duration": round(float(duration), 3),
        "avg_logprob": None if avg_logprob is None else round(float(avg_logprob), 3),
    }


def revision(seg: int, rev: int, lang: str | None, text: str, words: list[Word], reason: str) -> dict:
    return {
        "type": "revision",
        "seg": seg,
        "rev": rev,
        "reason": reason,
        "lang": lang,
        "text": text,
        "stable": len(words),
        "words": _words(words),
    }


def stats(payload: dict) -> dict:
    return {"type": "stats", **payload}


def error(code: str, message: str) -> dict:
    return {"type": "error", "code": code, "message": message}


def done(payload: dict | None = None) -> dict:
    return {"type": "done", **(payload or {})}
