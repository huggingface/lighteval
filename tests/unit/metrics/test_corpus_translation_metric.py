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

import pytest

from lighteval.metrics.metrics_corpus import CorpusLevelTranslationMetric
from lighteval.metrics.sample_preparator import GenerativeCorpusMetricInput


@pytest.mark.parametrize("metric_type", ["bleu", "chrf", "chrf++", "ter"])
def test_corpus_translation_metric_multiple_predictions(metric_type, caplog):
    metric = CorpusLevelTranslationMetric(metric_type)
    single = GenerativeCorpusMetricInput(
        golds=["The contract starts after written approval."],
        preds=["The contract starts after written approval."],
    )
    multiple = GenerativeCorpusMetricInput(
        golds=["The contract starts after written approval."],
        preds=[
            "The contract starts after written approval.",
            "The contract starts before written approval.",
        ],
    )

    expected = metric.compute_corpus([single])
    with caplog.at_level("INFO"):
        actual = metric.compute_corpus([multiple])

    assert actual == pytest.approx(expected)
    assert "Multiple predictions present, keeping only the first prediction" in caplog.text
