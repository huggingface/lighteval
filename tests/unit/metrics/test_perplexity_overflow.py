import math

import pytest

from lighteval.metrics.metrics_corpus import CorpusLevelPerplexityMetric
from lighteval.metrics.sample_preparator import PerplexityPreparator
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.requests import Doc


@pytest.mark.parametrize(("metric_type", "normalizer"), [("perplexity", 1), ("weighted_perplexity", 2)])
def test_perplexity_with_very_low_likelihood(metric_type, normalizer):
    doc = Doc(query="two words", choices=None, gold_index=0)
    prepare = PerplexityPreparator("words")
    metric = CorpusLevelPerplexityMetric(metric_type)

    regular = prepare.prepare(doc, ModelResponse(logprobs=[-1.0, -2.0]))
    unlikely = prepare.prepare(doc, ModelResponse(logprobs=[-1000.0, -1000.0]))

    assert metric.compute_corpus([regular]) == pytest.approx(math.exp(3 / normalizer))
    assert metric.compute_corpus([unlikely]) == math.inf
