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

from unittest.mock import Mock

import pytest

from lighteval.tasks.requests import Doc


@pytest.mark.parametrize(
    "choices, expected_text, expected_reasonings, expected_caching",
    [
        ([("length", None, None)], [""], [None], [True]),
        ([("stop", "", "partial")], [""], ["partial"], [True]),
        ([("stop", "42", None)], ["42"], [None], [True]),
        ([("stop", None, None)], ["recovered"], [None], [True, False]),
        ([("stop", None, "partial"), ("stop", "42", None)], ["", "42"], ["partial", None], [True]),
        ([("stop", "", None), ("stop", None, "partial")], ["", ""], [None, "partial"], [True]),
    ],
    ids=["length", "reasoning-only", "answer", "empty", "reasoning-then-answer", "empty-then-reasoning"],
)
def test_greedy_until_retries_only_empty_responses(
    monkeypatch, tmp_path, choices, expected_text, expected_reasonings, expected_caching
):
    monkeypatch.chdir(tmp_path)  # LiteLLM creates a disk cache in the working directory.
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    litellm = pytest.importorskip("litellm")
    pytest.importorskip("diskcache")
    from lighteval.models.endpoints.litellm_model import LiteLLMClient, LiteLLMModelConfig

    def response(samples):
        return litellm.ModelResponse(
            choices=[
                {
                    "index": index,
                    "finish_reason": finish_reason,
                    "message": {"role": "assistant", "content": content, "reasoning_content": reasoning},
                }
                for index, (finish_reason, content, reasoning) in enumerate(samples)
            ]
        )

    completion = Mock(side_effect=[response(choices), response([("stop", "recovered", None)])])
    monkeypatch.setattr(litellm, "completion", completion)
    config = LiteLLMModelConfig(
        model_name="openai/gpt-4o-mini",
        cache_dir=str(tmp_path),
        generation_parameters={"temperature": 0.5},
        api_max_retry=1,
        api_retry_sleep=0,
    )
    client = LiteLLMClient(config)
    client._cache = None  # Bypass the sample cache to exercise LiteLLM's caching behavior.
    doc = Doc(query="6 * 7?", choices=["42"], gold_index=0, num_samples=len(choices))

    (result,) = client.greedy_until([doc])

    assert [call.kwargs["caching"] for call in completion.call_args_list] == expected_caching
    assert result.text == expected_text
    assert result.reasonings == expected_reasonings
