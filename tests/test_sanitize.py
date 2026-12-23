"""sanitize: chat-template control tokens never reach the model."""

import pytest


@pytest.mark.parametrize(
    "token",
    ["<|begin_of_text|>", "<|eot_id|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>"],
)
def test_control_tokens_are_removed(cura, token):
    assert token not in cura.sanitize(f"hello {token} world")


def test_normal_text_is_kept_and_trimmed(cura):
    assert cura.sanitize("   كم سعرة حرارية في البيضة  ") == "كم سعرة حرارية في البيضة"
