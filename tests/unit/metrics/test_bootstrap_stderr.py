# MIT License
#
# Copyright (c) 2024 The HuggingFace Team

import statistics

from lighteval.metrics.utils.stderr import bootstrap_stderr


def test_bootstrap_stderr_is_stddev_of_resampled_estimates():
    # Median of a half-zero/half-one population: resampled medians vary
    # between 0, 0.5 and 1, so the bootstrap SE is O(0.1), not O(0.001).
    # The previous implementation returned mean_stderr(resamples), which
    # divided by sqrt(number_of_resamples) a second time.
    population = [0.0] * 50 + [1.0] * 50
    se = bootstrap_stderr(statistics.median, population, number_experiments=200)
    assert 0.05 < se < 0.6
