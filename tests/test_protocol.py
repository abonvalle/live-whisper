from __future__ import annotations

import pytest

from server import protocol


def test_parse_start_message_defaults():
    message = protocol.parse_client_message('{"type": "start"}')
    assert isinstance(message, protocol.StartMessage)
    assert message.language == "auto"
    assert message.sample_rate == 16000
    assert message.keyterms == []


def test_parse_start_message_with_options():
    message = protocol.parse_client_message(
        '{"type":"start","language":"fr","sample_rate":48000,"keyterms":["Gemma"]}'
    )
    assert message.language == "fr"
    assert message.sample_rate == 48000
    assert message.keyterms == ["Gemma"]


def test_parse_config_and_control_messages():
    assert isinstance(protocol.parse_client_message('{"type":"config"}'), protocol.ConfigMessage)
    assert isinstance(protocol.parse_client_message('{"type":"flush"}'), protocol.FlushMessage)
    assert isinstance(protocol.parse_client_message('{"type":"stop"}'), protocol.StopMessage)


def test_parse_rejects_unknown_type():
    with pytest.raises(ValueError) as error:
        protocol.parse_client_message('{"type":"nope"}')
    assert "type" in str(error.value)


def test_parse_rejects_invalid_json():
    with pytest.raises(ValueError):
        protocol.parse_client_message("audio/webm;codecs=opus")


def test_legacy_mime_detection():
    assert protocol.looks_like_legacy_mime("audio/webm;codecs=opus")
    assert not protocol.looks_like_legacy_mime('{"type":"start"}')


def test_partial_message_shape():
    from server.engine.base import Word

    message = protocol.partial(3, 2, "fr", "bonjour", 1, [Word("bonjour", 0.0, 0.4, 0.9)], 1.2)
    assert message["type"] == "partial"
    assert message["seg"] == 3 and message["stable"] == 1
    assert message["words"][0]["w"] == "bonjour"
    assert message["words"][0]["s"] == 0.0


def test_error_and_done_messages():
    assert protocol.error("busy", "no")["code"] == "busy"
    assert protocol.done({"finals": 1})["type"] == "done"
    assert protocol.vad(True, 0.1234)["level"] == 0.1234
