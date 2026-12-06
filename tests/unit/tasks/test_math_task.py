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

from lighteval.models.model_output import ModelResponse
from lighteval.tasks.tasks.math import TASKS_TABLE, math_prompt


LINE = {"problem": "What is $1+1$?", "solution": "Adding gives $1+1=\\boxed{2}$."}


@pytest.mark.parametrize("task", TASKS_TABLE, ids=lambda task: task.name)
def test_math_maj_at_n_compares_boxed_answers(task):
    doc = math_prompt(LINE, task.name)
    metric = task.metrics[0].sample_level_fn

    correct = ModelResponse(text=["So the sum is $\\boxed{2}$."] * 4)
    wrong = ModelResponse(text=["So the sum is $\\boxed{3}$."] * 4)

    assert metric.compute(doc, correct) == 1
    assert metric.compute(doc, wrong) == 0


@pytest.mark.parametrize("task", TASKS_TABLE, ids=lambda task: task.name)
def test_math_maj_at_n_votes_on_normalized_answers(task):
    metric = task.metrics[0].sample_level_fn
    samples = ["$\\boxed{\\frac12}$", "$\\boxed{\\frac{1}{2}}$", "$\\boxed{3}$", "$\\boxed{4}$"]

    half = math_prompt({"problem": "What is $1/2$?", "solution": "It is $\\boxed{\\frac{1}{2}}$."}, task.name)
    assert metric.compute(half, ModelResponse(text=samples)) == 1


@pytest.mark.parametrize("answer", ["\\boxed{\\sqrt}", "\\boxed{\\frac}"])
def test_math_maj_at_n_scores_a_truncated_command_as_wrong(answer):
    task = TASKS_TABLE[0]
    doc = math_prompt(LINE, task.name)
    metric = task.metrics[0].sample_level_fn
    assert metric.compute(doc, ModelResponse(text=[answer] * 4)) == 0
