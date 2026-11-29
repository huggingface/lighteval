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

import pytest

from lighteval.tasks.multilingual.tasks.swiss_legal.metrics import process_judge_response_freeform_gpt


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("The correctness score: [[1]]", 1.0),
        ("The correctness score: [[0]]", 0.0),
        ("The correctness score: [[1.0]]", 1.0),
        # Out-of-range verdicts are clamped to the codebook's [0, 1] scale.
        ("The correctness score: [[2]]", 1.0),
        ("The correctness score: [[1.2]]", 1.0),
        ("The correctness score: [[1x2]]", 0.0),
    ],
)
def test_process_judge_response_freeform_gpt_accepts_integer_verdicts(response: str, expected: float) -> None:
    assert process_judge_response_freeform_gpt(response) == expected
