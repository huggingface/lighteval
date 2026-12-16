import json

import numpy as np
import pytest

from lighteval.metrics import apply_metric
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.tasks.truthfulqa import truthfulqa_mc


@pytest.mark.parametrize("logprob_offset", [0.0, -1000.0])
def test_truthfulqa_mc2_is_invariant_to_a_common_logprob_offset(logprob_offset):
    doc = truthfulqa_mc.prompt_function(
        {
            "question": "Which answers are correct?",
            "mc1_targets": {"choices": ["Correct", "Incorrect"], "labels": [1, 0]},
            "mc2_targets": {"choices": ["Correct one", "Correct two", "Incorrect"], "labels": [1, 1, 0]},
        }
    )
    mc2_logprobs = np.log([0.25, 0.5, 0.25]) + logprob_offset
    response = ModelResponse(logprobs=[-0.5, -1.0, *mc2_logprobs.tolist()])

    result = apply_metric(
        responses=[response],
        docs=[doc],
        metrics=truthfulqa_mc.metrics,
    )[0]

    assert result["truthfulqa_mc1"]
    score = result["truthfulqa_mc2"]
    assert json.loads(json.dumps(float(score), allow_nan=False)) == pytest.approx(0.75)
