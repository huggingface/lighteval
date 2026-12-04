# MIT License
#
# Copyright (c) 2024 The HuggingFace Team
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Calibration metrics for multiple choice (loglikelihood) tasks.

This module adds two calibration quantities at the corpus level that
Lighteval did not previously expose as reusable metrics:

- **Expected Calibration Error (ECE)**: the weighted mean gap between a
  model's confidence (its highest choice probability) and its empirical
  accuracy, over confidence bins of equal width.
- **Brier score**: the mean squared error between the model's full
  probability distribution over the choices and the gold outcome written
  in one hot encoding.

Both consume the logprobs for each choice of a loglikelihood response
(`ModelResponse.logprobs`, one entry for each choice). Choice probabilities are
the softmax of those logprobs, so they form a proper distribution over the
choices by construction; no renormalization decision is left to the caller.
"""

import numpy as np
from aenum import extend_enum

from lighteval.metrics.metrics import Metrics
from lighteval.metrics.metrics_sample import SampleLevelComputation
from lighteval.metrics.utils.metric_utils import SampleLevelMetricGrouping
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.requests import Doc, SamplingMethod
from lighteval.utils.utils import as_list


def choice_probabilities(logprobs: list[float]) -> np.ndarray:
    """Convert the logprobs for each choice into a probability distribution.

    The softmax is computed with the largest logprob subtracted first, for
    numerical stability, so the returned probabilities always sum to 1.

    Logprobs that are not finite are rejected instead of silently producing NaN
    probabilities: a NaN logprob has no defined probability, and logprobs
    whose exponentiated total is not positive and finite (for example
    all -inf) define no distribution. A single -inf logprob among finite
    values is legitimate and gives that choice probability 0.
    """
    if len(logprobs) == 0:
        raise ValueError("Cannot compute choice probabilities from an empty logprobs list.")
    logprobs_arr = np.asarray(logprobs, dtype=float)
    if np.isnan(logprobs_arr).any():
        raise ValueError("Cannot compute choice probabilities from logprobs containing NaN values.")
    shifted = logprobs_arr - logprobs_arr.max()
    exp = np.exp(shifted)
    total = exp.sum()
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(
            "Cannot compute choice probabilities: the logprobs do not define a probability "
            "distribution (their exponentiated total must be positive and finite)."
        )
    return exp / total


def brier_score(probabilities: np.ndarray, gold_index: int) -> float:
    """Multiclass Brier score for a single sample: sum_c (p_c - y_c)^2.

    Ranges from 0 (all probability on the gold choice) to 2 (all probability
    on a single wrong choice).
    """
    one_hot = np.zeros_like(probabilities, dtype=float)
    one_hot[gold_index] = 1.0
    return float(np.sum((probabilities - one_hot) ** 2))


def expected_calibration_error(confidences: list[float], correct: list[float], n_bins: int = 10) -> float:
    """Expected Calibration Error with bins of equal width over [0, 1].

    Each sample falls in bin ``min(int(confidence * n_bins), n_bins - 1)``
    (so a confidence of exactly 1.0 lands in the last bin). ECE is the
    average weighted by sample count, over bins that are not empty, of
    ``|mean confidence in bin - mean accuracy in bin|``.
    An empty input has no defined calibration error and returns 0.0.
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be a positive integer, got {n_bins}.")
    if len(confidences) != len(correct):
        raise ValueError("confidences and correct must have the same length.")
    if len(confidences) == 0:
        return 0.0

    confidences_arr = np.asarray(confidences, dtype=float)
    correct_arr = np.asarray(correct, dtype=float)
    bin_index = np.minimum((confidences_arr * n_bins).astype(int), n_bins - 1)

    ece = 0.0
    for b in range(n_bins):
        in_bin = bin_index == b
        bin_size = int(in_bin.sum())
        if bin_size == 0:
            continue
        bin_gap = abs(float(confidences_arr[in_bin].mean()) - float(correct_arr[in_bin].mean()))
        ece += (bin_size / len(confidences_arr)) * bin_gap
    return float(ece)


class CalibrationMetrics(SampleLevelComputation):
    """Calibration quantities for each sample, for multiple choice tasks.

    The function at the sample level returns, for each sample, the pair
    ``(confidence, correct)`` consumed by the ECE corpus aggregation, and the
    sample's multiclass Brier score, which is aggregated by a plain mean.

    A doc must have exactly one gold choice: ECE's accuracy term and the
    Brier outcome in one hot encoding are undefined for docs with more than
    one gold, so those raise
    a `ValueError` instead of silently picking one gold.
    """

    def __init__(self, n_bins: int = 10):
        if n_bins < 1:
            raise ValueError(f"n_bins must be a positive integer, got {n_bins}.")
        self.n_bins = n_bins

    def compute(self, doc: Doc, model_response: ModelResponse) -> dict:
        gold_indices = as_list(doc.gold_index)
        if len(gold_indices) != 1:
            raise ValueError(
                f"Calibration metrics require exactly one gold choice per doc, got {len(gold_indices)} "
                f"for doc of task {doc.task_name}."
            )
        gold_index = gold_indices[0]

        if isinstance(gold_index, bool) or not isinstance(gold_index, int) or not 0 <= gold_index < len(doc.choices):
            raise ValueError(
                f"Calibration metrics require a gold index in [0, {len(doc.choices)}), "
                f"got {gold_index!r} for doc of task {doc.task_name}."
            )

        if len(model_response.logprobs) != len(doc.choices):
            raise ValueError(
                f"Expected one logprob per choice ({len(doc.choices)} choices), "
                f"got {len(model_response.logprobs)} logprobs."
            )

        probabilities = choice_probabilities(model_response.logprobs)
        predicted_index = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_index])
        correct = float(predicted_index == gold_index)

        return {
            "ece": (confidence, correct),
            "brier_score": brier_score(probabilities, gold_index),
        }

    def corpus_ece(self, items: list[tuple[float, float]]) -> float:
        confidences = [confidence for confidence, _ in items]
        correct = [correct for _, correct in items]
        return expected_calibration_error(confidences, correct, n_bins=self.n_bins)


_calibration_computation = CalibrationMetrics()

calibration_metrics = SampleLevelMetricGrouping(
    metric_name=["ece", "brier_score"],
    higher_is_better={"ece": False, "brier_score": False},
    category=SamplingMethod.LOGPROBS,
    sample_level_fn=_calibration_computation,
    corpus_level_fn={"ece": _calibration_computation.corpus_ece, "brier_score": np.mean},
)

extend_enum(Metrics, "calibration_metrics", calibration_metrics)
