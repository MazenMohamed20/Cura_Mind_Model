"""detect_language: which language the answer should be written in."""


def test_english_question(cura):
    assert cura.detect_language("How many calories are in two eggs?") == "english"


def test_arabic_question(cura):
    assert cura.detect_language("كم سعرة حرارية في البيضة") == "arabic"


def test_mostly_english_with_one_arabic_word_is_arabic(cura):
    # The secondary check exists for exactly this: a keyword in Arabic means
    # the person wants an Arabic answer.
    assert cura.detect_language("What is بروتين exactly?") == "arabic"


def test_letters_free_input_defaults_to_english(cura):
    assert cura.detect_language("123 ???") == "english"
    assert cura.detect_language("") == "english"
