import pytest

from lighteval.metrics import apply_metric
from lighteval.metrics.metrics import Metrics
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.requests import Doc


@pytest.mark.parametrize(
    ("references", "prediction", "expected"),
    [
        (["piano", "guitar"], "guitar", 100),
        (["guitar", "piano"], "guitar", 100),
        (["piano", "guitar"], "violin", 0),
        (["guitar"], "guitar", 100),
    ],
)
def test_rouge_t5_selects_best_reference(references, prediction, expected):
    doc = Doc(query="The instrument of Lee DeWyze is", choices=references, gold_index=list(range(len(references))))
    scores = apply_metric(
        docs=[doc],
        responses=[ModelResponse(text=[prediction])],
        metrics=[Metrics.rouge_t5.value],
    )[0]

    assert scores["rouge1"] == pytest.approx(expected)
    assert scores["rougeLsum"] == pytest.approx(expected)
