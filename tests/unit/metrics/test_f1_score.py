import pytest

from lighteval.metrics.metrics_sample import F1_score
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.requests import Doc


def _f1(gold: str, pred: str) -> float:
    return F1_score().compute(
        Doc(query="q", choices=[gold], gold_index=0),
        ModelResponse(text=[pred]),
    )


@pytest.mark.parametrize(
    ("gold", "pred", "expected"),
    [
        # repeated tokens must count, not collapse into a set
        ("red blue", "red red red blue", 2 / 3),
        ("red red blue", "red blue", 0.8),
        # unchanged behaviour
        ("red blue", "red blue", 1.0),
        ("red blue", "green yellow", 0.0),
        ("red blue", "", 0.0),
    ],
)
def test_f1_counts_token_occurrences(gold: str, pred: str, expected: float) -> None:
    assert _f1(gold, pred) == pytest.approx(expected)


def test_f1_empty_gold_is_zero() -> None:
    assert _f1("", "red") == 0.0
