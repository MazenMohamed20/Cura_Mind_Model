"""classify: the keyword rules that pick a response shape."""

import pytest


@pytest.mark.parametrize(
    "question, expected",
    [
        ("How many calories are in two eggs?", "nutrition"),
        ("Give me a recipe for lentil soup", "recipe"),
        ("How to build a weekly meal plan", "steps"),
        ("Which is better, rice or bread?", "compare"),
        ("Is it safe to skip breakfast?", "yesno"),
        ("Tell me about fibre", "general"),
        ("كم بروتين في البيضة", "nutrition"),
        ("هل الحليب مفيد", "yesno"),
    ],
)
def test_question_type(cura, question, expected):
    assert cura.classify(question) == expected


def test_every_result_has_a_format_instruction(cura):
    samples = [
        "How many calories in a banana?",
        "How to start running",
        "Is coffee bad for me?",
        "Compare oats and cornflakes",
        "Give me a recipe for hummus",
        "Hello",
    ]
    for question in samples:
        qtype = cura.classify(question)
        assert qtype in cura.FORMAT_INSTRUCTIONS
