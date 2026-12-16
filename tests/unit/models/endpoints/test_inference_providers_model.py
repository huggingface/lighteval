# MIT License

# Copyright (c) 2024 The HuggingFace Team

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lighteval.models.endpoints.inference_providers_model import InferenceProvidersClient
from lighteval.models.model_input import GenerationParameters
from lighteval.tasks.requests import Doc


def mock_inference_provider(response) -> tuple[InferenceProvidersClient, AsyncMock]:
    model = object.__new__(InferenceProvidersClient)
    model.generation_parameters = GenerationParameters(temperature=0.7)
    model.model_name = "test-model"
    model.parallel_calls_count = 1
    model.API_MAX_RETRY = 1
    model.API_RETRY_SLEEP = 0
    model.prompt_manager = SimpleNamespace(prepare_prompt_api=lambda doc: [{"role": "user", "content": doc.query}])
    create = AsyncMock(return_value=response)
    model.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return model, create


@pytest.mark.parametrize(
    ("contents", "expected"),
    [
        ([None, "answer"], ["", "answer"]),
        (["answer", None], ["answer", ""]),
        (["first", "second"], ["first", "second"]),
    ],
)
def test_preserves_inference_provider_completions(contents, expected):
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content)) for content in contents]
    )
    model, create = mock_inference_provider(response)

    result = model.greedy_until([Doc(query="question", choices=["answer"], gold_index=0, num_samples=2)])

    assert result[0].text == expected
    assert create.await_args.kwargs["n"] == 2


def test_response_without_choices_is_rejected():
    model, create = mock_inference_provider(SimpleNamespace(choices=[]))

    with pytest.raises(ValueError, match="Some entries are not annotated"):
        model.greedy_until([Doc(query="question", choices=["answer"], gold_index=0)])

    create.assert_awaited_once()
