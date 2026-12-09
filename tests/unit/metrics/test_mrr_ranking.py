import pytest

from lighteval.metrics.metrics_sample import MRR, Recall
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.requests import Doc


@pytest.mark.parametrize(
    ("logprobs", "gold_index", "reciprocal_rank"),
    [
        ([-2.0, -2.0, -2.0], 2, 1 / 3),
        ([-2.0, -2.0, -2.0], [1, 2], 1 / 2),
        ([-2.0, -1.0, -3.0], 1, 1.0),
    ],
)
def test_reciprocal_rank_from_ordered_choices(logprobs, gold_index, reciprocal_rank):
    doc = Doc(query="Question", choices=["A", "B", "C"], gold_index=gold_index)
    response = ModelResponse(logprobs=logprobs)

    assert MRR().compute(doc, response) == pytest.approx(reciprocal_rank)
    assert (reciprocal_rank == 1.0) == bool(Recall(k=1).compute(doc, response))
