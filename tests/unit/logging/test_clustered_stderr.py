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

from types import SimpleNamespace

import numpy as np
import pytest

from lighteval.logging.info_loggers import MetricsLogger
from lighteval.metrics.utils.stderr import clustered_mean_stderr, mean_stderr


def test_matches_unclustered_stderr_when_every_sample_is_its_own_cluster():
    values = [0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0]
    assert clustered_mean_stderr(values, list(range(len(values)))) == pytest.approx(mean_stderr(values))


def test_aggregate_clusters_the_stderr_of_a_mean():
    # 4 passages, 5 questions each; a model gets every question on a passage
    # right or every one wrong. There are 4 independent outcomes, not 20, so
    # the stderr is that of the 4 passage means, std / sqrt(4).
    task = SimpleNamespace(aggregation=lambda: {"em": np.mean})
    logger = MetricsLogger()
    unclustered = MetricsLogger()
    for passage in range(4):
        for _ in range(5):
            score = {"em": 1.0 if passage < 2 else 0.0}
            logger.log("drop", score, cluster_id=f"passage-{passage}")
            unclustered.log("drop", score)

    logger.aggregate({"drop": task}, bootstrap_iters=1000)
    unclustered.aggregate({"drop": task}, bootstrap_iters=1000)

    assert logger.metric_aggregated["drop"]["em"] == pytest.approx(0.5)
    assert logger.metric_aggregated["drop"]["em_stderr"] == pytest.approx(np.std([1, 1, 0, 0], ddof=1) / 2)
    assert unclustered.metric_aggregated["drop"]["em_stderr"] == pytest.approx(0.1147, abs=1e-4)
