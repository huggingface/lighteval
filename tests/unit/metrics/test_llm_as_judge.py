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

from unittest.mock import patch

import pytest

from lighteval.metrics.utils.llm_as_judge import JudgeLM


def _make_judge(backend_options: dict | None):
    return JudgeLM(
        model="test-model",
        templates=lambda **_: [],
        process_judge_response=lambda x: x,
        judge_backend="openai",
        backend_options=backend_options,
    )


@pytest.mark.parametrize(
    "backend_options, expected_concurrent_requests",
    [
        (None, 10),  # default, unchanged from before the fix
        ({}, 10),
        ({"concurrent_requests": 5}, 5),
    ],
)
def test_call_api_parallel_honors_concurrent_requests(backend_options, expected_concurrent_requests):
    judge = _make_judge(backend_options)

    with patch("lighteval.metrics.utils.llm_as_judge.ThreadPoolExecutor") as mock_executor_cls:
        mock_executor = mock_executor_cls.return_value.__enter__.return_value
        mock_executor.map.return_value = ["a", "b"]

        results = judge._JudgeLM__call_api_parallel(["a", "b"])

        mock_executor_cls.assert_called_once_with(expected_concurrent_requests)
        assert results == ["a", "b"]
