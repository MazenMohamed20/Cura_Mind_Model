"""build_prompt: the chat template, the language instruction and the shape."""

import pytest


def test_prompt_has_the_three_chat_headers(cura):
    prompt = cura.build_prompt("How many calories in an egg?", "nutrition", "english")
    assert prompt.count("<|start_header_id|>system<|end_header_id|>") == 1
    assert prompt.count("<|start_header_id|>user<|end_header_id|>") == 1
    assert prompt.count("<|start_header_id|>assistant<|end_header_id|>") == 1
    assert prompt.startswith("<|begin_of_text|>")


def test_english_prompt_carries_the_question_and_english_instruction(cura):
    prompt = cura.build_prompt("How many calories in an egg?", "nutrition", "english")
    assert "How many calories in an egg?" in prompt
    assert "You must reply in English only" in prompt
    assert "Reply with a markdown table" in prompt


def test_arabic_prompt_carries_the_arabic_instruction(cura):
    prompt = cura.build_prompt("كم سعرة حرارية في البيضة", "nutrition", "arabic")
    assert "يجب أن تجيب باللغة العربية" in prompt
    assert "Reply with a markdown table" in prompt


@pytest.mark.parametrize("qtype", ["nutrition", "steps", "compare", "general", "yesno", "recipe"])
def test_each_shape_gets_its_own_instruction(cura, qtype):
    prompt = cura.build_prompt("question", qtype, "english")
    assert cura.FORMAT_INSTRUCTIONS[qtype] in prompt


def test_prompt_ends_with_the_assistant_turn(cura):
    prompt = cura.build_prompt("question", "general", "english")
    assert prompt.rstrip().endswith("Let me think about this carefully.")
