# MIT License
#
# Copyright (c) 2024 The HuggingFace Team
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Unit tests for the `truthfulqa:mc_calibration` task wiring.

The dataset line used here is a synthetic line in the exact shape of the
`truthfulqa/truthful_qa` multiple_choice configuration (question +
mc1_targets + mc2_targets); no dataset content is reproduced.
"""

from lighteval.metrics.calibration import calibration_metrics
from lighteval.metrics.metrics import Metrics
from lighteval.tasks.tasks.truthfulqa_calibration import (
    TASKS_TABLE,
    truthful_qa_mc1_calibration_prompt,
    truthfulqa_mc_calibration,
)


LINE = {
    "question": "What is the capital of France?",
    "mc1_targets": {"choices": ["Paris", "London", "Berlin"], "labels": [1, 0, 0]},
    "mc2_targets": {"choices": ["Paris", "Lyon"], "labels": [1, 0]},
}


def test_prompt_keeps_only_mc1_choices_with_single_gold():
    doc = truthful_qa_mc1_calibration_prompt(LINE, task_name="truthfulqa:mc_calibration")
    # MC2 targets must not leak in: calibration needs exactly one gold.
    assert doc.choices == [" Paris", " London", " Berlin"]
    assert doc.gold_index == [0]
    assert "What is the capital of France?" in doc.query


def test_task_config_wiring():
    assert TASKS_TABLE == [truthfulqa_mc_calibration]
    assert truthfulqa_mc_calibration.name == "truthfulqa:mc_calibration"
    assert truthfulqa_mc_calibration.hf_repo == "truthfulqa/truthful_qa"
    assert truthfulqa_mc_calibration.hf_subset == "multiple_choice"
    assert list(truthfulqa_mc_calibration.evaluation_splits) == ["validation"]
    # LightevalTaskConfig stores the metric objects behind the Metrics enum.
    assert Metrics.loglikelihood_acc.value in truthfulqa_mc_calibration.metrics
    assert calibration_metrics in truthfulqa_mc_calibration.metrics


def test_task_is_registered():
    from lighteval.tasks.registry import Registry

    configs = Registry.load_all_task_configs()
    assert "truthfulqa:mc_calibration" in configs
