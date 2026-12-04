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

"""Unit tests for the calibration metrics (ECE and Brier score).

All expected values below are computed by hand in the comments from the
stated probabilities, so the tests check the implementation against the
definitions, not against itself.
"""

import math

import numpy as np
import pytest

from lighteval.metrics.calibration import (
    CalibrationMetrics,
    brier_score,
    choice_probabilities,
    expected_calibration_error,
)
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.requests import Doc


def logprobs_of(probabilities: list[float]) -> list[float]:
    """Logprobs whose softmax is (up to float error) the given distribution."""
    return [math.log(p) for p in probabilities]


# A corpus of four samples over 3 choices, used by several tests.
# (probabilities, gold_index)
SAMPLES = [
    ([0.5, 0.3, 0.2], 0),  # pred 0, conf 0.5, correct
    ([0.6, 0.25, 0.15], 1),  # pred 0, conf 0.6, wrong
    ([0.1, 0.7, 0.2], 1),  # pred 1, conf 0.7, correct
    ([0.34, 0.33, 0.33], 2),  # pred 0, conf 0.34, wrong
]
# Brier scores for each sample, computed by hand, sum_c (p_c - y_c)^2:
# A: 0.5^2... (0.5-1)^2 + 0.3^2 + 0.2^2 = 0.25 + 0.09 + 0.04 = 0.38
# B: 0.6^2 + (0.25-1)^2 + 0.15^2 = 0.36 + 0.5625 + 0.0225 = 0.945
# C: 0.1^2 + (0.7-1)^2 + 0.2^2 = 0.01 + 0.09 + 0.04 = 0.14
# D: 0.34^2 + 0.33^2 + (0.33-1)^2 = 0.1156 + 0.1089 + 0.4489 = 0.6734
EXPECTED_BRIER = [0.38, 0.945, 0.14, 0.6734]
# Mean Brier: (0.38 + 0.945 + 0.14 + 0.6734) / 4 = 2.1384 / 4 = 0.5346
EXPECTED_MEAN_BRIER = 0.5346
# ECE with 10 bins: confidences 0.5, 0.6, 0.7, 0.34 fall in bins 5, 6, 7, 3,
# each alone in its bin, so ECE = (|0.5-1| + |0.6-0| + |0.7-1| + |0.34-0|) / 4
# = (0.5 + 0.6 + 0.3 + 0.34) / 4 = 1.74 / 4 = 0.435
EXPECTED_ECE_10_BINS = 0.435
# ECE with 2 bins: bin 0 holds only sample D (conf 0.34, wrong):
# gap 0.34, weight 1/4 -> 0.085. Bin 1 holds A, B, C: mean confidence
# (0.5+0.6+0.7)/3 = 0.6, mean accuracy 2/3, gap 1/15, weight 3/4 -> 0.05.
# ECE = 0.085 + 0.05 = 0.135
EXPECTED_ECE_2_BINS = 0.135


def make_doc(gold_index) -> Doc:
    return Doc(task_name="test", query="Q?", choices=[" a", " b", " c"], gold_index=gold_index)


class TestChoiceProbabilities:
    def test_softmax_recovers_distribution(self):
        probs = choice_probabilities(logprobs_of([0.5, 0.3, 0.2]))
        assert probs == pytest.approx([0.5, 0.3, 0.2])
        assert probs.sum() == pytest.approx(1.0)

    def test_uniform_logprobs_give_uniform_probabilities(self):
        probs = choice_probabilities([0.0, 0.0, 0.0, 0.0])
        assert probs == pytest.approx([0.25, 0.25, 0.25, 0.25])

    def test_empty_logprobs_raise(self):
        with pytest.raises(ValueError, match="empty"):
            choice_probabilities([])

    def test_nan_logprobs_raise(self):
        with pytest.raises(ValueError, match="NaN"):
            choice_probabilities([float("nan"), -1.0, -2.0])

    def test_all_negative_infinite_logprobs_raise(self):
        with pytest.raises(ValueError, match="probability distribution"):
            choice_probabilities([float("-inf"), float("-inf")])

    def test_single_negative_infinite_logprob_gives_zero_probability(self):
        probs = choice_probabilities([0.0, float("-inf")])
        assert probs == pytest.approx([1.0, 0.0])


class TestBrierScore:
    def test_hand_computed_values(self):
        for (probabilities, gold_index), expected in zip(SAMPLES, EXPECTED_BRIER):
            assert brier_score(np.array(probabilities), gold_index) == pytest.approx(expected)

    def test_perfect_prediction_scores_zero(self):
        assert brier_score(np.array([1.0, 0.0, 0.0]), 0) == pytest.approx(0.0)

    def test_confidently_wrong_scores_two(self):
        assert brier_score(np.array([1.0, 0.0, 0.0]), 1) == pytest.approx(2.0)


class TestExpectedCalibrationError:
    def test_hand_computed_10_bins(self):
        confidences = [0.5, 0.6, 0.7, 0.34]
        correct = [1.0, 0.0, 1.0, 0.0]
        assert expected_calibration_error(confidences, correct, n_bins=10) == pytest.approx(EXPECTED_ECE_10_BINS)

    def test_hand_computed_2_bins(self):
        confidences = [0.5, 0.6, 0.7, 0.34]
        correct = [1.0, 0.0, 1.0, 0.0]
        assert expected_calibration_error(confidences, correct, n_bins=2) == pytest.approx(EXPECTED_ECE_2_BINS)

    def test_perfectly_calibrated_bin_scores_zero(self):
        # Both samples in bin 5, mean confidence 0.5, mean accuracy 0.5.
        assert expected_calibration_error([0.5, 0.5], [1.0, 0.0], n_bins=10) == pytest.approx(0.0)

    def test_confidence_of_one_lands_in_last_bin(self):
        assert expected_calibration_error([1.0], [1.0], n_bins=10) == pytest.approx(0.0)
        assert expected_calibration_error([1.0], [0.0], n_bins=10) == pytest.approx(1.0)

    def test_empty_input_is_zero(self):
        assert expected_calibration_error([], [], n_bins=10) == 0.0

    def test_single_class_outcomes(self):
        # All correct, all in bin 9: gap |0.95 - 1| weighted by 1.
        assert expected_calibration_error([0.95, 0.95], [1.0, 1.0], n_bins=10) == pytest.approx(0.05)
        # All wrong, all in bin 9: gap |0.95 - 0| weighted by 1.
        assert expected_calibration_error([0.95, 0.95], [0.0, 0.0], n_bins=10) == pytest.approx(0.95)

    def test_mismatched_lengths_raise(self):
        with pytest.raises(ValueError, match="same length"):
            expected_calibration_error([0.5], [1.0, 0.0])

    def test_nonpositive_bins_raise(self):
        with pytest.raises(ValueError, match="n_bins"):
            expected_calibration_error([0.5], [1.0], n_bins=0)


class TestCalibrationMetricsComputation:
    def test_sample_level_outputs(self):
        metric = CalibrationMetrics()
        for (probabilities, gold_index), expected_brier in zip(SAMPLES, EXPECTED_BRIER):
            output = metric.compute(make_doc(gold_index), ModelResponse(logprobs=logprobs_of(probabilities)))
            confidence, correct = output["ece"]
            assert confidence == pytest.approx(max(probabilities))
            assert correct == float(int(np.argmax(probabilities)) == gold_index)
            assert output["brier_score"] == pytest.approx(expected_brier)

    def test_grouping_corpus_values(self):
        from lighteval.metrics.calibration import calibration_metrics

        per_sample = [
            calibration_metrics.compute_sample(
                doc=make_doc(gold_index),
                model_response=ModelResponse(logprobs=logprobs_of(probabilities)),
            )
            for probabilities, gold_index in SAMPLES
        ]
        aggregations = calibration_metrics.get_corpus_aggregations()
        ece = aggregations["ece"]([sample["ece"] for sample in per_sample])
        brier = aggregations["brier_score"]([sample["brier_score"] for sample in per_sample])
        assert ece == pytest.approx(EXPECTED_ECE_10_BINS)
        assert brier == pytest.approx(EXPECTED_MEAN_BRIER)

    def test_multi_gold_doc_raises(self):
        metric = CalibrationMetrics()
        with pytest.raises(ValueError, match="exactly one gold"):
            metric.compute(make_doc([0, 1]), ModelResponse(logprobs=logprobs_of([0.5, 0.3, 0.2])))

    def test_logprobs_length_mismatch_raises(self):
        metric = CalibrationMetrics()
        with pytest.raises(ValueError, match="one logprob per choice"):
            metric.compute(make_doc(0), ModelResponse(logprobs=logprobs_of([0.5, 0.5])))

    def test_empty_logprobs_raise(self):
        metric = CalibrationMetrics()
        with pytest.raises(ValueError, match="one logprob per choice"):
            metric.compute(make_doc(0), ModelResponse(logprobs=[]))

    def test_invalid_n_bins_raise(self):
        with pytest.raises(ValueError, match="n_bins"):
            CalibrationMetrics(n_bins=0)

    def test_negative_gold_index_raises(self):
        # kyrgyz_winogrande_prompt emits gold -1 on its empty answer
        # branch. It used to be silently scored: Brier treated -1 as
        # the last choice while ECE counted the prediction wrong.
        metric = CalibrationMetrics()
        with pytest.raises(ValueError, match="gold index"):
            metric.compute(make_doc(-1), ModelResponse(logprobs=logprobs_of([0.5, 0.3, 0.2])))

    def test_none_gold_index_raises(self):
        # serbian_eval_prompt emits gold None on its MMLU branch when
        # the answer matches no choice. It used to be silently scored:
        # the vector in one hot encoding broadcast to all ones and Brier exceeded 2.
        metric = CalibrationMetrics()
        with pytest.raises(ValueError, match="gold index"):
            metric.compute(make_doc(None), ModelResponse(logprobs=logprobs_of([0.5, 0.3, 0.2])))

    def test_out_of_range_gold_index_raises(self):
        # A gold past the last choice used to crash with an unnamed
        # numpy IndexError from the Brier assignment in one hot encoding.
        metric = CalibrationMetrics()
        with pytest.raises(ValueError, match="gold index"):
            metric.compute(make_doc(5), ModelResponse(logprobs=logprobs_of([0.5, 0.3, 0.2])))

    def test_single_element_list_gold_scores(self):
        # The shipped truthfulqa:mc_calibration prompt always emits
        # gold_index as a list with a single element; that form must score.
        # Expected values are sample B of SAMPLES (gold 1).
        metric = CalibrationMetrics()
        output = metric.compute(make_doc([1]), ModelResponse(logprobs=logprobs_of([0.6, 0.25, 0.15])))
        confidence, correct = output["ece"]
        assert confidence == pytest.approx(0.6)
        assert correct == 0.0
        assert output["brier_score"] == pytest.approx(0.945)

    def test_nan_logprobs_raise(self):
        metric = CalibrationMetrics()
        with pytest.raises(ValueError, match="NaN"):
            metric.compute(make_doc(0), ModelResponse(logprobs=[float("nan"), -1.0, -2.0]))


class TestRegistration:
    def test_metric_registered_in_metrics_enum(self):
        from lighteval.metrics.calibration import calibration_metrics  # noqa: F401
        from lighteval.metrics.metrics import Metrics

        assert Metrics.calibration_metrics.value is calibration_metrics
        assert calibration_metrics.metric_name == ["ece", "brier_score"]
        assert calibration_metrics.higher_is_better == {"ece": False, "brier_score": False}
