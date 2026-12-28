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

import asyncio

import pytest
from inspect_ai.model import ChatMessageUser, ModelOutput
from inspect_ai.scorer import Target
from inspect_ai.solver import TaskState

from lighteval.metrics.metrics import multichoice_scorer


def _make_state(completion: str, choices: list[str] | None) -> TaskState:
    return TaskState(
        model="mockllm/model",
        sample_id=1,
        epoch=1,
        input="Choose the best option.",
        messages=[ChatMessageUser(content="Choose the best option.")],
        choices=choices,
        output=ModelOutput.from_content("mockllm/model", completion),
    )


@pytest.mark.parametrize(
    "choices,target_letter,completion,expected_value",
    [
        # Correct answers across all 4 choices
        (["opt0", "opt1", "opt2", "opt3"], "A", "The final answer is A.", "C"),
        (["opt0", "opt1", "opt2", "opt3"], "B", "The final answer is B.", "C"),
        (["opt0", "opt1", "opt2", "opt3"], "C", "The final answer is C.", "C"),
        (["opt0", "opt1", "opt2", "opt3"], "D", "The final answer is D.", "C"),
        # The word "Answer" must not be mistaken for choice A
        (["opt0", "opt1", "opt2", "opt3"], "C", "Answer: C", "C"),
        # Wrong answers on non-A targets must score Incorrect (regression: [] == [] previously returned "C")
        (["opt0", "opt1", "opt2", "opt3"], "B", "The final answer is D.", "I"),
        (["opt0", "opt1", "opt2", "opt3"], "C", "The final answer is B.", "I"),
        (["opt0", "opt1", "opt2", "opt3"], "D", "I cannot determine the answer.", "I"),
        # More than 4 choices (e.g., 10-option MMLU-Pro)
        ([f"opt{i}" for i in range(10)], "J", "Answer: J", "C"),
        ([f"opt{i}" for i in range(10)], "J", "Answer: H", "I"),
        # Choices embedded in prompt (state.choices empty) still extract letters beyond A
        ([], "C", "Answer: C", "C"),
        ([], "C", "Answer: D", "I"),
        # Unextractable gold and prediction must never match as empty lists
        (["opt0", "opt1", "opt2", "opt3"], "", "No option here.", "I"),
    ],
)
def test_multichoice_scorer_extracts_all_choices(choices, target_letter, completion, expected_value):
    score_fn = multichoice_scorer()
    state = _make_state(completion=completion, choices=choices)
    result = asyncio.run(score_fn(state, Target(target_letter)))
    assert result.value == expected_value
    if expected_value == "C":
        assert target_letter in result.answer
