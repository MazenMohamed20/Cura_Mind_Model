<p align="center">
  <img src="https://raw.githubusercontent.com/MazenMohamed20/MazenMohamed20/main/assets/24-repo-curamind-local.png" alt="curamind-local" width="100%">
</p>

# CuraMind API

An LLM chatbot API for health, nutrition and calorie questions in Arabic and English, served with `aiohttp` and a local GGUF model.

CuraMind is a conversational assistant: you send a question, it answers in the same language. It does one thing, a single prompt to a language model per request. There is **no retrieval or RAG pipeline, no vector database, and no agent or tool-calling workflow** in this repository.

This is the local-model version, which runs a GGUF model through `llama-cpp-python`. A Gemini-backed variant of the same API lives in `gemini-version/`.

## What it does

For each `POST /ask` request the server:

1. Rate-limits by client IP (10 requests per rolling 60 seconds) and rejects questions over 600 characters.
2. Strips chat-template control tokens from the input (basic prompt-injection hygiene).
3. Detects whether the question is Arabic or English.
4. Classifies it with keyword rules into one of six types: `nutrition`, `recipe`, `steps`, `compare`, `yesno` or `general`.
5. Builds a prompt with a system message and a format instruction for that type, for example a markdown table with a total row for nutrition questions, or numbered steps for how-to questions.
6. Runs the model (one inference at a time) with a 90-second timeout, cleans the output, and returns it with the type, language and latency.

The system prompt tells the model to recommend a qualified professional for questions about medication, dosages or mental-health crises. Answers are model output and can be wrong. This is not medical advice.

## API

### `POST /ask`

```json
{ "question": "How many calories are in 2 eggs?" }
```

```json
{
  "response": "...",
  "type": "nutrition",
  "lang": "english",
  "time_ms": 1200
}
```

Errors: `400` for invalid JSON, an empty question or one that is too long; `429` when rate limited; `504` on timeout; `500` on inference failure.

### `GET /health`

Returns `status`, `model_loaded`, `model`, `ctx`, `threads`, `timeout`, `uptime_sec` and, when `psutil` is installed, `memory_mb`. It responds `503` if the model failed to load.

The response shapes above are taken from the code. `time_ms` and the example values are illustrative.

## Model

At startup the app downloads `model.gguf` from the Hugging Face repository `MazenMohamed10/Cura_Mind_Model` into `/tmp` and loads it with `llama-cpp-python` (context 1,024, 4 threads, batch 128). The repository does not state which base model or training data the GGUF file contains, and no evaluation of answer quality is included.

## Stack

Python, aiohttp, llama-cpp-python, huggingface-hub, psutil.

## Repository layout

```
app.py                     the local GGUF service
requirements.txt           pinned dependencies
gemini-version/oo.py       the Gemini version of the same service
tests/                     the test suite, no model needed (see tests/README.md)
.github/                   dependabot and the test workflow
```

## Run it locally

```bash
git clone https://github.com/MazenMohamed20/Cura_Mind_Model.git
cd Cura_Mind_Model
pip install -r requirements.txt
python app.py
```

The first start downloads the model, so it needs internet access and enough disk and RAM for the GGUF file. The server listens on `http://localhost:8001`.

```bash
curl -X POST http://localhost:8001/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How many calories are in 2 eggs?"}'
```

Settings (`PORT`, `MAX_TOKENS`, `N_THREADS`, `N_CTX`, `N_BATCH`, `TIMEOUT_SEC`, `RATE_LIMIT`) are constants near the top of `app.py`. Set `LLAMA_USE_MLOCK=1` to lock the model in memory on hosts that allow it.

## Tests

```bash
pip install aiohttp pytest
python -m pytest tests -q
```

37 tests over the logic that does not need the model: language detection, the keyword classifier that picks a response shape, the prompt template, the rate limiter and the response cleaner. `tests/conftest.py` stubs the GGUF download and the model object, so the suite needs no weights, no GPU and no network, and runs in a fraction of a second.

`.github/workflows/tests.yml` runs the same command on every push and pull request. `tests/README.md` says what each file pins and what a red run means.

## Limitations

- Answers come from a small local model with no source grounding, so facts, calorie counts and medical content need checking.
- One request is processed at a time; others queue.
- CORS is open to all origins and there is no authentication.
- Question classification is keyword-based.

## Author

Mazen Mohamed Fayez, [@MazenMohamed20](https://github.com/MazenMohamed20)




