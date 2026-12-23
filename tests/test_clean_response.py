"""clean_response: strip the thinking line, the chat tokens and blank runs."""

import pytest


def test_english_thinking_line_is_dropped(cura):
    text = "Let me think about this carefully.\n\nTwo eggs have about 140 calories."
    assert cura.clean_response(text, "english") == "Two eggs have about 140 calories."


def test_arabic_thinking_line_is_dropped(cura):
    text = "دعني أفكر في هذا بعناية.\n\nالبيضة تحتوي على 70 سعرة حرارية."
    assert cura.clean_response(text, "arabic") == "البيضة تحتوي على 70 سعرة حرارية."


def test_chat_tokens_are_removed(cura):
    assert "<|eot_id|>" not in cura.clean_response("answer<|eot_id|>", "english")


def test_blank_line_runs_collapse(cura):
    text = "First line\n\n\n\nSecond line"
    assert cura.clean_response(text, "english") == "First line\n\nSecond line"


def test_plain_answer_is_unchanged(cura):
    assert cura.clean_response("Two eggs have about 140 calories.", "english") == (
        "Two eggs have about 140 calories."
    )
