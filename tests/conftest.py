"""Import app.py without a model and without the network.

app.py downloads a GGUF file at import time and calls sys.exit(1) when
llama-cpp-python is missing, so importing it in a test runner needs both pieces
stubbed first. Only the download and the model object are fake here: every
function the tests call is the real one from app.py.
"""

import sys
import types
from pathlib import Path

import pytest


def _install_stubs():
    if "huggingface_hub" not in sys.modules:
        hf = types.ModuleType("huggingface_hub")
        hf.hf_hub_download = lambda **kwargs: "/tmp/cura-test-model.gguf"
        sys.modules["huggingface_hub"] = hf

    if "llama_cpp" not in sys.modules:
        llama_cpp = types.ModuleType("llama_cpp")

        class _FakeLlama:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def __call__(self, **kwargs):
                return {"choices": [{"text": "stub answer"}]}

        llama_cpp.Llama = _FakeLlama
        sys.modules["llama_cpp"] = llama_cpp


_install_stubs()

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def cura():
    import app

    return app


@pytest.fixture(autouse=True)
def clear_rate_store(cura):
    cura._rate_store.clear()
    yield
    cura._rate_store.clear()
