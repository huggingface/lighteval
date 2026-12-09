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


from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lighteval.metrics.metrics import Metrics
from lighteval.models.dummy.dummy_model import DummyModelConfig
from lighteval.pipeline import ParallelismManager, Pipeline, PipelineParameters
from lighteval.tasks.lighteval_task import LightevalTask, LightevalTaskConfig
from lighteval.tasks.requests import Doc, SamplingMethod
from lighteval.utils.cache_management import SampleCache


def format_row(row, task_name):
    return Doc(query=row["question"], choices=[row["answer"]], gold_index=0, task_name=task_name)


@pytest.mark.parametrize("metric_names", ["exact_match", ["judgment_a", "judgment_b"]])
def test_metric_options_set_generation_count_before_building_docs(monkeypatch, tmp_path, metric_names):
    metric = replace(Metrics.exact_match.value, metric_name=metric_names)
    config = LightevalTaskConfig(
        name="custom_sampling_task",
        prompt_function=format_row,
        hf_repo="local",
        hf_subset="default",
        hf_avail_splits=["test"],
        evaluation_splits=["test"],
        metrics=[metric],
    )
    task = LightevalTask(config)
    task.dataset = {"test": [{"question": "What is 2 + 2?", "answer": "4"}]}
    monkeypatch.setattr(LightevalTask, "load_datasets", lambda *args: None)
    registry = SimpleNamespace(load_tasks=lambda: {task.full_name: task}, task_to_configs={task.name: [config]})
    model_config = DummyModelConfig(model_name="dummy", cache_dir=str(tmp_path))
    cache_before = SampleCache(model_config)
    cache_before._init_registry(registry)
    task_id_before = cache_before.get_task_id(task.full_name, SamplingMethod.GENERATIVE)
    monkeypatch.setattr("lighteval.pipeline.Registry", lambda **kwargs: registry)
    pipeline = Pipeline.__new__(Pipeline)
    pipeline.pipeline_parameters = PipelineParameters(launcher_type=ParallelismManager.NONE)
    pipeline.evaluation_tracker = Mock()
    pipeline._metric_options = (
        {metric_names: {"num_samples": 8}}
        if isinstance(metric_names, str)
        else {"judgment_a": {"num_samples": 8}, "judgment_b": {"num_samples": 4}}
    )

    pipeline._init_tasks_and_requests(tasks=task.full_name)

    [doc] = pipeline.sampling_docs[SamplingMethod.GENERATIVE]
    assert doc.num_samples == 8
    assert config.num_samples == [8]

    cache_after = SampleCache(model_config)
    cache_after._init_registry(registry)
    task_id_after = cache_after.get_task_id(task.full_name, SamplingMethod.GENERATIVE)
    assert cache_after.get_cache_path(task_id_after) != cache_before.get_cache_path(task_id_before)
