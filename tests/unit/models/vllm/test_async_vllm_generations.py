import asyncio
import importlib.util
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lighteval.models.vllm import vllm_model
from lighteval.tasks.requests import Doc
from lighteval.utils import imports


@pytest.fixture
def async_model_class(monkeypatch):
    # Import a private module copy so this engine-double test also runs without vLLM.
    spec = importlib.util.spec_from_file_location("_vllm_model_for_unit_test", vllm_model.__file__)
    module = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as patch:
        patch.setattr(imports, "requires", lambda *packages: lambda value: value)
        spec.loader.exec_module(module)
    return module.AsyncVLLMModel


@pytest.mark.parametrize("use_logits", [False, True])
def test_async_generation_keeps_each_completion_and_its_logprobs(async_model_class, use_logits):
    model = async_model_class.__new__(async_model_class)
    outputs = [
        SimpleNamespace(
            text=f"sample {index}",
            token_ids=[token],
            logprobs=[{token: SimpleNamespace(logprob=logprob)}] if use_logits else None,
        )
        for index, token, logprob in ((1, 11, -0.5), (2, 22, -1.5))
    ]
    model._async_batch = AsyncMock(return_value=[SimpleNamespace(outputs=outputs, prompt_token_ids=[2, 3])])
    doc = Doc(query="Prompt", choices=[""], gold_index=0, num_samples=2, use_logits=use_logits)

    [response] = asyncio.run(model.greedy_until([doc]))

    assert response.input_tokens == [2, 3]
    assert response.text == ["sample 1", "sample 2"]
    assert response.output_tokens == [[11], [22]]
    assert response.logprobs == ([-0.5, -1.5] if use_logits else [])
