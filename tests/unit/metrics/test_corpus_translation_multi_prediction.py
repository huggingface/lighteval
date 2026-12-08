"""compute_corpus must not crash when a sample carries several predictions.

SacreBLEU metric objects are instances, so logging `metric.__name__` raised
AttributeError before the first prediction was kept (#1561). The multi-
prediction input must score like the first-prediction-only control.
"""

import pytest

from lighteval.metrics.sample_preparator import GenerativeCorpusMetricInput
from lighteval.metrics.metrics_corpus import CorpusLevelTranslationMetric

GOLDS = ["The contract starts after written approval."]
MULTI_PREDS = ["The contract starts after written approval.", "The contract starts before written approval."]
FIRST_ONLY = ["The contract starts after written approval."]


def _items(preds):
    return [GenerativeCorpusMetricInput(golds=GOLDS, preds=preds)]


@pytest.mark.parametrize("metric_name", ["bleu", "chrf", "chrf++", "ter"])
def test_multi_prediction_scores_like_first_only(metric_name):
    metric = CorpusLevelTranslationMetric(metric_name)
    multi = float(metric.compute_corpus(_items(MULTI_PREDS)))
    first_only = float(metric.compute_corpus(_items(FIRST_ONLY)))
    assert multi == pytest.approx(first_only)
