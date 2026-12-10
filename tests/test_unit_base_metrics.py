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
import torch

from lighteval.metrics.dynamic_metrics import (
    LogLikelihoodAccMetric,
    MultilingualQuasiExactMatchMetric,
    MultilingualQuasiF1ScoreMetric,
    NormalizedMultiChoiceProbMetric,
    ProbabilityMetric,
)
from lighteval.metrics.imports import bert_scorer
from lighteval.metrics.metrics_sample import BertScore, ExactMatches
from lighteval.metrics.normalizations import LogProbCharNorm, helm_normalizer
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.requests import Doc
from lighteval.utils.language import Language


@pytest.mark.parametrize(
    ("references", "expected"),
    [(["lower match"], 0.6), (["matching summary"], 1.0), (["lower match", "matching summary"], 1.0)],
)
def test_bert_score_uses_best_reference(monkeypatch, references, expected):
    scorer = bert_scorer.BERTScorer(model_type="test-model", num_layers=1, device="cpu")
    scorer._model = torch.nn.Linear(2, 2)
    scorer._tokenizer = SimpleNamespace(sep_token_id=0, cls_token_id=1)

    def embed_sentences(sentences, *args, **kwargs):
        embeddings = torch.tensor([[1.0, 0.0] if s == "matching summary" else [0.6, 0.8] for s in sentences])
        token_weights = torch.ones((len(sentences), 1))
        return embeddings.unsqueeze(1), token_weights.bool(), token_weights

    monkeypatch.setattr(bert_scorer, "get_bert_embedding", embed_sentences)
    metric = BertScore(normalize_gold=str.strip, normalize_pred=str.strip)
    metric.bert_scorer = scorer
    doc = Doc(
        query="Summarize the article.",
        choices=[" " + ref for ref in references],
        gold_index=list(range(len(references))),
    )
    response = ModelResponse(text=["unprocessed"], text_post_processed=["matching summary "])

    assert metric.compute(doc, response) == pytest.approx(
        {"BERTScore-P": expected, "BERTScore-R": expected, "BERTScore-F": expected}
    )


class TestBaseMetrics:
    def test_exact_match(self):
        em = ExactMatches(strip_strings=True)

        res = em.compute_one_item(
            "The quick brown fox jumps over the lazy dog",
            "The quick brown fox jumps over the lazy dog",
        )
        assert res == 1

        res = em.compute_one_item(
            " The quick brown fox jumps over the lazy dog\n",
            "\n The quick brown fox jumps over the lazy dog ",
        )
        assert res == 1

        res = em.compute_one_item(
            "The quick brown fox jumps over the lazy dog",
            "The quick brown fox jumps over the lazy dog.",
        )
        assert res == 0

        res = em.compute_one_item("The quick brown fox jumps over the lazy dog", "")
        assert res == 0

        res = em.compute_one_item("", "")
        assert res == 0

    def test_quasi_exact_match(self):
        em = ExactMatches(normalize_gold=helm_normalizer, normalize_pred=helm_normalizer)

        res = em.compute_one_item(
            "The quick brown fox jumps over the lazy dog",
            "The quick brown fox jumps over the lazy dog",
        )
        assert res == 1

        res = em.compute_one_item(
            " The quick brown fox jumps over the lazy dog\n",
            "\n The quick brown fox jumps over the lazy dog ",
        )
        assert res == 1

        res = em.compute_one_item(
            "The quick brown fox jumps over the lazy dog",
            "The quick brown fox jumps over the lazy dog.",
        )
        assert res == 1

        res = em.compute_one_item("the quick brown fox, jumps over lazy dog", "quick brown fox jumps over lazy dog.")
        assert res == 1

        res = em.compute_one_item("The quick brown fox jumps over the lazy dog", "")
        assert res == 0

        res = em.compute_one_item("", "")
        assert res == 0

    def test_prefix_exact_match(self):
        em = ExactMatches(
            strip_strings=True,
            type_exact_match="prefix",
        )

        res = em.compute_one_item(
            "The quick brown fox jumps over the lazy dog",
            "The quick brown fox jumps over the lazy dog",
        )
        assert res == 1

        res = em.compute_one_item(
            "The quick brown fox jumps over the lazy dog",
            "The quick brown fox jumps over the lazy dog. And some other stories.",
        )
        assert res == 1

        res = em.compute_one_item(
            "  The quick brown fox jumps over the lazy dog\n",
            "\n The quick brown fox jumps over the lazy dog",
        )
        assert res == 1

        res = em.compute_one_item(
            "The quick brown fox jumps over the lazy dog",
            "The quick brown fox jumps over the lazy dog.",
        )
        assert res == 1

        res = em.compute_one_item(
            "The quick brown fox jumps over the lazy dog",
            "the quick brown fox jumps over lazy dog. And some other stories.",
        )
        assert res == 0

        res = em.compute_one_item("The quick brown fox jumps over the lazy dog", "")
        assert res == 0

        res = em.compute_one_item(
            "The quick brown fox jumps over the lazy dog",
            "Complete mismatch",
        )
        assert res == 0

        res = em.compute_one_item("", "")
        assert res == 0

    def test_prefix_quasi_exact_match(self):
        em = ExactMatches(
            normalize_gold=helm_normalizer,
            normalize_pred=helm_normalizer,
            type_exact_match="prefix",
        )
        res = em.compute_one_item(
            "The quick brown fox jumps over the lazy dog",
            "The quick brown fox jumps over the lazy dog",
        )
        assert res == 1

        res = em.compute_one_item(
            "The quick brown fox jumps over the lazy dog",
            "The quick brown fox jumps over the lazy dog. And some other stories.",
        )
        assert res == 1

        res = em.compute_one_item(
            "The quick Brown fox jumps over the lazy dog",
            "the quick brown fox jumps over lazy dog. And some other stories.",
        )
        assert res == 1

        res = em.compute_one_item(
            "  The quick brown fox jumps over the lazy dog\n",
            "\n The quick brown fox jumps over the lazy dog",
        )
        assert res == 1

        res = em.compute_one_item(
            "The quick brown fox jumps over the lazy dog",
            "The quick brown fox jumps over the lazy dog.",
        )
        assert res == 1

        res = em.compute_one_item("The quick brown fox jumps over the lazy dog", "")
        assert res == 0

        res = em.compute_one_item(
            "The quick brown fox jumps over the lazy dog",
            "Complete mismatch",
        )
        assert res == 0

        res = em.compute_one_item("", "")
        assert res == 0

    def test_prob(self):
        doc = Doc(query="Test query", choices=["A", "B", "C"], gold_index=0, task_name="test")

        # Simple case
        model_response = ModelResponse(logprobs=np.log([0.7]))
        prob_metric = ProbabilityMetric()
        result = prob_metric.compute_sample(doc=doc, model_response=model_response)
        assert result[prob_metric.metric_name] == pytest.approx(0.7)

        # Aggregation function test
        model_response = ModelResponse(logprobs=np.log([0.7, 0.1]))
        prob_min_metric = ProbabilityMetric(aggregation_function=np.min)
        result = prob_min_metric.compute_sample(doc=doc, model_response=model_response)
        assert result[prob_metric.metric_name] == pytest.approx(0.1)

    def test_mc_probability_metric(self):
        doc = Doc(query="Test query", choices=["A", "B", "C"], gold_index=0, task_name="test")
        model_response = ModelResponse(logprobs=np.log([0.35, 0.1, 0.05]))

        mc_prob_metric = NormalizedMultiChoiceProbMetric()

        result = mc_prob_metric.compute_sample(
            doc=doc,
            model_response=model_response,
        )
        assert result[mc_prob_metric.metric_name] == pytest.approx(0.7)

        doc = Doc(query="Test query", choices=["AA", "BB", "CCC"], gold_index=1, task_name="test")
        model_response = ModelResponse(logprobs=np.log([0.1**2, 0.35**2, 0.05**3]))

        prob_norm_metric = NormalizedMultiChoiceProbMetric(normalization=LogProbCharNorm())
        result = prob_norm_metric.compute_sample(
            doc=doc,
            model_response=model_response,
        )
        assert result[prob_norm_metric.metric_name] == pytest.approx(0.7)

    def test_acc(self):
        # Test without normalization
        doc = Doc(query="Test query", choices=["A", "B", "C", "D"], gold_index=0, task_name="test")
        model_response = ModelResponse(logprobs=np.log([0.7, 0.2, 0.3, 0.4]))

        acc_metric = LogLikelihoodAccMetric()
        result = acc_metric.compute_sample(
            doc=doc,
            model_response=model_response,
        )
        assert result[acc_metric.metric_name] == 1  # The highest logprob (3.0) is at index 3, which is not in gold_ixs

        # Test 0 acc
        doc = Doc(query="Test query", choices=["A", "B", "C", "D"], gold_index=0, task_name="test")
        model_response = ModelResponse(logprobs=np.log([0.1, 0.2, 0.3, 0.4]))
        result = acc_metric.compute_sample(
            doc=doc,
            model_response=model_response,
        )
        assert result[acc_metric.metric_name] == 0

        # Test with normalization
        doc = Doc(query="Test query", choices=["ABCDE", "AB"], gold_index=0, task_name="test")
        model_response = ModelResponse(logprobs=np.log([0.5, 0.6]))
        acc_norm_metric = LogLikelihoodAccMetric(normalization=LogProbCharNorm())
        result_norm = acc_norm_metric.compute_sample(
            doc=doc,
            model_response=model_response,
        )
        assert (
            result_norm[acc_norm_metric.metric_name] == 1
        )  # After normalization, "ABCDE" should have the highest score

        # Test with multiple correct solutions
        doc = Doc(query="Test query", choices=["A", "B", "C", "D"], gold_index=[1, 3], task_name="test")
        model_response = ModelResponse(logprobs=np.log([0.5, 0.6, 0.7, 0.8]))
        result_multi = acc_metric.compute_sample(
            doc=doc,
            model_response=model_response,
        )
        assert result_multi[acc_metric.metric_name] == 1

        # Test when the highest logprob is not in gold_ixs
        doc = Doc(query="Test query", choices=["A", "B", "C", "D"], gold_index=[1, 2], task_name="test")
        model_response = ModelResponse(logprobs=[0.5, 0.6, 0.7, 0.8])
        result_incorrect = acc_metric.compute_sample(
            doc=doc,
            model_response=model_response,
        )
        assert result_incorrect[acc_metric.metric_name] == 0

    def test_f1_dynamic_metric(self):
        """
        Tests that normalization works correctly. We don't test the behavior of the F1_score class as it should be already tested.
        """

        doc = Doc(query="Test query", choices=["hello world"], gold_index=[0], task_name="test")
        model_response = ModelResponse(text=["hello, the world"])

        # Normalization test
        f1_metric = MultilingualQuasiF1ScoreMetric(language=Language.ENGLISH)
        result = f1_metric.compute_sample(
            doc=doc,
            model_response=model_response,
        )
        assert result[f1_metric.metric_name] == 1

        model_response = ModelResponse(text=["hello, the world how"])
        f1_metric = MultilingualQuasiF1ScoreMetric(language=Language.ENGLISH, aggregation_function=np.min)
        result = f1_metric.compute_sample(
            doc=doc,
            model_response=model_response,
        )
        # 2 * (precision * recall) / (precision + recall) = 2 * (1 * 2/3) / (1 + 2/3) = 0.8
        assert result[f1_metric.metric_name] == 0.8

    def test_exact_match_dynamic_metric(self):
        """
        Tests that normalization works correctly. We don't test the behavior of the ExactMatch class as it should be already tested.
        """
        doc = Doc(query="Test query", choices=["hello world"], gold_index=[0], task_name="test")
        model_response = ModelResponse(text=["hello, the world"])

        # Normalization test
        em_metric = MultilingualQuasiExactMatchMetric(language=Language.ENGLISH, match_type="full")
        result = em_metric.compute_sample(
            doc=doc,
            model_response=model_response,
        )
        assert result[em_metric.metric_name] == 1

        model_response = ModelResponse(text=["hello, the world how"])
        em_metric = MultilingualQuasiExactMatchMetric(language=Language.ENGLISH, match_type="full")
        result = em_metric.compute_sample(
            doc=doc,
            model_response=model_response,
        )
        assert result[em_metric.metric_name] == 0

    @pytest.mark.skip(reason="Need to understand what it does.")
    def test_pass_at_k_estimator(self):
        assert False

    @pytest.mark.skip(reason="Using nltk metric function, no need to test.")
    def test_f1_score_quasi(self):
        assert False

    @pytest.mark.skip(reason="Using nltk metric function, no need to test.")
    def test_f1(self):
        assert False
