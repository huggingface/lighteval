import pytest

from lighteval.metrics import apply_metric
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.lighteval_task import LightevalTask
from lighteval.tasks.requests import SamplingMethod
from lighteval.tasks.tasks.glue import glue_stsb


@pytest.mark.parametrize(
    ("predictions", "pearson", "spearman"),
    [
        ([" 0.25 ", "2.5", "4.75"], 1.0, 1.0),
        (["4.75", "2.5", "0.25"], -1.0, -1.0),
        (["not a score", "2.5", "4.75"], 0.992215357, 1.0),
        (["nan", "2.5", "4.75"], 0.992215357, 1.0),
        (["6", "2.5", "4.75"], 0.992215357, 1.0),
    ],
)
def test_stsb_uses_generated_similarity_scores(predictions, pearson, spearman):
    task = LightevalTask(glue_stsb)
    assert task.sampling_methods == [SamplingMethod.GENERATIVE]
    docs = [
        task.formatter({"sentence1": "First sentence", "sentence2": "Second sentence", "label": label})
        for label in (0.25, 2.5, 4.75)
    ]
    assert len({doc.query for doc in docs}) == 1
    responses = [ModelResponse(text=[prediction]) for prediction in predictions]
    scores = apply_metric(docs=docs, responses=responses, metrics=task.metrics)
    aggregates = task.aggregation()

    assert aggregates["pearson"]([score["pearson"] for score in scores]) == pytest.approx(pearson)
    assert aggregates["spearman"]([score["spearman"] for score in scores]) == pytest.approx(spearman)
