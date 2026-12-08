from unittest.mock import Mock

import pytest

from lighteval.models.model_output import ModelResponse
from lighteval.pipeline import Pipeline
from lighteval.tasks.requests import Doc, SamplingMethod


@pytest.mark.parametrize("response_count", [None, 0, 1, 3])
def test_evaluation_rejects_incomplete_or_extra_responses(response_count):
    pipeline = object.__new__(Pipeline)
    pipeline.sampling_docs = {
        SamplingMethod.GENERATIVE: [
            Doc(query="first", choices=["yes"], gold_index=0, task_name="task"),
            Doc(query="second", choices=["yes"], gold_index=0, task_name="task"),
        ],
    }
    pipeline.tasks_dict = {"task": Mock(metrics=[])}
    pipeline.evaluation_tracker = Mock()
    response_groups = {}
    if response_count is not None:
        response_groups[SamplingMethod.GENERATIVE] = [ModelResponse(text=["yes"]) for _ in range(response_count)]

    with pytest.raises(ValueError, match=rf"GENERATIVE expected 2 model responses, got {response_count or 0}"):
        pipeline._compute_metrics(response_groups)

    pipeline.evaluation_tracker.metrics_logger.log.assert_not_called()
