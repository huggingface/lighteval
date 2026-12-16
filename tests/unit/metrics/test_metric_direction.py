"""Direction (`higher_is_better`) of the perplexity metrics.

Perplexity and bits-per-byte are lower-is-better: a candidate with perplexity 12
is a better model than one with perplexity 25. The flag is not cosmetic. It is
serialized into the `config_tasks` block of `results_*.json`, so anything that
compares or ranks runs from that file, or from a table built out of it, reads the
wrong direction and reports the worse model as the better one.
"""

from dataclasses import asdict

import pytest

from lighteval.metrics.metrics import Metrics
from lighteval.metrics.metrics_corpus import CorpusLevelPerplexityMetric
from lighteval.tasks.tasks.bold import TASKS_TABLE as BOLD_TASKS


def _metric_value(metric):
    """`Metrics` members are aenum members; the metric itself is their value."""
    return getattr(metric, "value", metric)


PERPLEXITY_METRICS = [
    _metric_value(metric)
    for metric in Metrics
    if isinstance(_metric_value(metric).corpus_level_fn, CorpusLevelPerplexityMetric)
]


def test_perplexity_metrics_are_lower_is_better():
    assert PERPLEXITY_METRICS, "no perplexity metric found, the Metrics enum or the filter changed"
    wrong_direction = [metric.metric_name for metric in PERPLEXITY_METRICS if metric.higher_is_better is not False]
    assert not wrong_direction, (
        "perplexity is lower-is-better, but these metrics report higher-is-better: " + ", ".join(wrong_direction)
    )


def test_bold_records_lower_is_better_for_its_perplexity_metric():
    """BOLD is the task that ships `Metrics.prediction_perplexity`."""
    assert BOLD_TASKS
    for task in BOLD_TASKS:
        for metric in task.metrics:
            metric = _metric_value(metric)
            if isinstance(metric.corpus_level_fn, CorpusLevelPerplexityMetric):
                assert metric.higher_is_better is False, (
                    f"{task.name} records {metric.metric_name} as higher-is-better"
                )


def test_serialized_config_carries_the_direction():
    """`config_tasks` in results_*.json is built with `asdict` on the task config."""
    serialized = asdict(_metric_value(Metrics.prediction_perplexity))
    assert serialized["higher_is_better"] is False


def _better(candidate_a: float, candidate_b: float, higher_is_better: bool) -> str:
    """How a comparison built from the recorded flag picks a winner."""
    a_wins = candidate_a > candidate_b if higher_is_better else candidate_a < candidate_b
    return "a" if a_wins else "b"


@pytest.mark.parametrize("perplexity_a, perplexity_b", [(12.0, 25.0), (25.0, 12.0)])
def test_comparison_picks_the_lower_perplexity(perplexity_a, perplexity_b):
    flag = _metric_value(Metrics.prediction_perplexity).higher_is_better
    winner = _better(perplexity_a, perplexity_b, flag)
    expected = "a" if perplexity_a < perplexity_b else "b"
    assert winner == expected, f"with higher_is_better={flag}, {perplexity_a} vs {perplexity_b} picked {winner}"
