# Tests

These tests cover the parts of `app.py` that do not need the model: language
detection, the keyword classifier that picks a response shape, the prompt
template, the rate limiter and the response cleaner.

`app.py` downloads a GGUF file at import time and exits the process when
llama-cpp-python is missing, so `tests/conftest.py` stubs the download and the
model object before importing it. Everything the tests call is the real code.

```bash
pip install aiohttp pytest
python -m pytest tests -q
```

## What each file covers

| File | What it pins |
| --- | --- |
| `test_language.py` | Arabic, English, a mostly-English question carrying an Arabic word, and input with no letters at all. |
| `test_classify.py` | The question types (`nutrition`, `recipe`, `steps`, `compare`, `yesno`, `general`) in both languages, and that every result has a format instruction. |
| `test_prompt.py` | The three chat-template headers, the question itself, the English and Arabic language instructions, and each shape's own instruction. |
| `test_sanitize.py` | Chat-template control tokens are removed and ordinary text is only trimmed. |
| `test_rate_limit.py` | Ten requests pass, the eleventh is refused, the 60-second window slides, and addresses are counted separately. |
| `test_clean_response.py` | The "let me think" line is dropped in both languages, chat tokens are removed, and blank-line runs collapse. |

## What a red run means

A red run means one of those rules broke, for example:

- a question that used to be answered with a nutrition table now falls through
  to `general`, because the keyword sets changed,
- the prompt template lost a header or a language instruction, which would make
  the model answer in the wrong language,
- the rate limiter stopped counting or stopped resetting, which is the one that
  protects the server.

It does not mean the model got worse. Nothing here loads the model, measures
answer quality, or touches the network. Fix the code or change the test on
purpose; do not merge a red run to clear it.
