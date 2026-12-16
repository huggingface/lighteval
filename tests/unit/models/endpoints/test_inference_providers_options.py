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


@pytest.mark.parametrize("override", [False, True])
def test_inference_provider_uses_task_generation_limits(override):
    model = object.__new__(InferenceProvidersClient)
    model.generation_parameters = (
        GenerationParameters(max_new_tokens=40, stop_tokens=["model stop"]) if override else GenerationParameters()
    )
    model.model_name = "test-model"
    model.parallel_calls_count = 1
    model.API_MAX_RETRY = 1
    model.API_RETRY_SLEEP = 0
    model.prompt_manager = SimpleNamespace(prepare_prompt_api=lambda doc: [{"role": "user", "content": doc.query}])

    async def complete(**kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=kwargs["messages"][0]["content"]))]
        )

    create = AsyncMock(side_effect=complete)
    model.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    docs = [
        Doc(query="first", choices=["one"], gold_index=0, stop_sequences=["first stop"], generation_size=13),
        Doc(query="second", choices=["two"], gold_index=0, stop_sequences=["second stop"], generation_size=23),
        Doc(query="default", choices=["three"], gold_index=0),
    ]

    results = model.greedy_until(docs)

    assert [result.text for result in results] == [["first"], ["second"], ["default"]]
    options = {
        call.kwargs["messages"][0]["content"]: (call.kwargs.get("max_tokens"), call.kwargs.get("stop"))
        for call in create.await_args_list
    }
    if override:
        assert options == dict.fromkeys(("first", "second", "default"), (40, ["model stop"]))
    else:
        assert options == {"first": (13, ["first stop"]), "second": (23, ["second stop"]), "default": (None, None)}
