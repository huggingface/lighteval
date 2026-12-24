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

from lighteval.tasks.lighteval_task import LightevalTask, LightevalTaskConfig
from lighteval.tasks.registry import Registry


def test_superset_expansion():
    """
    Tests that task info selector correctly handles supersets.
    """
    registry = Registry(tasks="storycloze|0")

    # The task list is saved as provided by the user
    assert registry.tasks_list == ["storycloze|0"]

    # But we expand the superset when loading the configurations
    assert set(registry.task_to_configs.keys()) == {"storycloze:2016", "storycloze:2018"}

    for task_name in {"storycloze:2016", "storycloze:2018"}:
        task_info: list[LightevalTaskConfig] = registry.task_to_configs[task_name]
        assert task_info[0].num_fewshots == 0


def test_superset_with_subset_task():
    """
    Tests that task info selector correctly handles if both superset and one of subset tasks are provided.
    """
    registry = Registry(tasks="mmlu|3,mmlu:abstract_algebra|5")

    # We have all mmlu tasks
    assert set(registry.tasks_list) == {"mmlu|3", "mmlu:abstract_algebra|5"}
    assert len(registry.task_to_configs.keys()) == 57

    task_info: list[LightevalTaskConfig] = registry.task_to_configs["mmlu:abstract_algebra"]
    assert {task_info[0].num_fewshots, task_info[1].num_fewshots} == {3, 5}


def test_cli_sampling_params():
    """
    Tests task setting the sampling parameters in CLI.
    """
    registry_no_sampling = Registry(tasks="math_500|0")

    task_info_no_sampling: list[LightevalTaskConfig] = registry_no_sampling.task_to_configs["math_500"]
    # Default values
    assert task_info_no_sampling[0].metrics[0].sample_level_fn.k == 1
    assert task_info_no_sampling[0].metrics[0].sample_level_fn.n == 1

    registry = Registry(tasks="math_500@k=2@n=10|0")

    task_info: list[LightevalTaskConfig] = registry.task_to_configs["math_500"]
    assert task_info[0].metrics[0].sample_level_fn.k == 2
    assert task_info[0].metrics[0].sample_level_fn.n == 10


def test_cli_sampling_params_update_metric_name():
    """
    Tests that the metric name reflects the sampling parameters passed in the CLI.

    The name must list the value of every parameter, otherwise two runs using different
    parameters are saved under the same results key.
    """
    registry = Registry(tasks="math_500@k=2@n=10|0")

    task_info: list[LightevalTaskConfig] = registry.task_to_configs["math_500"]
    assert task_info[0].metrics[0].metric_name == "pass@k:k=2&n=10"

    # Parameters not overridden in the CLI keep the value set in the task config
    registry_partial = Registry(tasks="math_500@n=5|0")
    task_info_partial: list[LightevalTaskConfig] = registry_partial.task_to_configs["math_500"]
    assert task_info_partial[0].metrics[0].metric_name == "pass@k:k=1&n=5"
    assert task_info_partial[0].metrics[0].sample_level_fn.k == 1

    # Without CLI parameters, the name set by the task config is left untouched
    registry_no_sampling = Registry(tasks="math_500|0")
    task_info_no_sampling: list[LightevalTaskConfig] = registry_no_sampling.task_to_configs["math_500"]
    assert task_info_no_sampling[0].metrics[0].metric_name == "pass@k:k=1&n=1"


def test_cli_sampling_params_metric_grouping():
    """
    Tests that CLI sampling parameters also reach metric groupings (g-pass@k), whose
    metric_name is a list of sub-metric names.
    """
    registry = Registry(tasks="aime25_gpassk@k=4@n=8|0")

    task_info: list[LightevalTaskConfig] = registry.task_to_configs["aime25_gpassk"]
    metric = task_info[0].metrics[0]
    assert metric.sample_level_fn.k == [4]
    assert metric.sample_level_fn.n == 8
    assert metric.metric_name == metric.sample_level_fn.metric_names
    assert all("@4" in name for name in metric.metric_name)
    assert set(metric.get_corpus_aggregations()) == set(metric.metric_name)


def test_cli_sampling_params_fail():
    """
    Tests task setting the sampling parameters in CLI failure when args are wrong.
    """
    # creation of object should fail
    with pytest.raises(ValueError):
        Registry("math_500@plop|0")


def test_task_group_expansion_with_subset_expansion():
    """
    Tests that task info selector correctly handles a group with task superset is provided.
    """
    registry = Registry(tasks="mmlu|0")

    # We have all mmlu tasks
    assert len(registry.task_to_configs.keys()) == 57


def test_invalid_task_creation():
    """
    Tests that tasks info registry correctly raises errors for invalid tasks
    """
    with pytest.raises(ValueError):
        Registry(tasks="custom|task_revision")


def test_task_duplicates():
    """
    Tests that task info selector correctly handles if duplicate tasks are provided.
    """
    registry = Registry(tasks="storycloze:2016|0,storycloze:2016|0")

    assert list(registry.tasks_list) == ["storycloze:2016|0"]


def test_task_creation():
    """
    Tests that tasks registry correctly creates tasks
    """
    registry = Registry(tasks="storycloze:2016|0")
    task = registry.load_tasks()["storycloze:2016|0"]

    assert isinstance(task, LightevalTask)
    assert task.name == "storycloze:2016"
