import json
import math
from unittest.mock import Mock

import pytest

from lighteval.logging.evaluation_tracker import EvaluationTracker
from lighteval.metrics.metrics_corpus import CorpusLevelPerplexityMetric
from lighteval.metrics.sample_preparator import PerplexityPreparator
from lighteval.models.dummy.dummy_model import DummyModelConfig
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.requests import Doc


def _strict_json_loads(contents):
    def reject_constant(token):
        pytest.fail(f"Unexpected non-finite JSON token: {token}")

    return json.loads(contents, parse_constant=reject_constant)


@pytest.mark.parametrize(("metric_type", "normalizer"), [("perplexity", 1), ("weighted_perplexity", 2)])
def test_perplexity_with_very_low_likelihood(tmp_path, metric_type, normalizer):
    doc = Doc(query="two words", choices=None, gold_index=0)
    prepare = PerplexityPreparator("words")
    metric = CorpusLevelPerplexityMetric(metric_type)

    regular = prepare.prepare(doc, ModelResponse(logprobs=[-1.0, -2.0]))
    unlikely = prepare.prepare(doc, ModelResponse(logprobs=[-1000.0, -1000.0]))

    finite_score = metric.compute_corpus([regular])
    overflow_score = metric.compute_corpus([unlikely])
    assert finite_score == pytest.approx(math.exp(3 / normalizer))
    assert overflow_score == math.inf

    tracker = EvaluationTracker(output_dir=str(tmp_path), save_details=False)
    tracker.general_config_logger.log_model_info(DummyModelConfig(model_name="test-model"))
    tracker.metrics_logger.metric_aggregated = {
        "regular": {metric_type: finite_score},
        "overflow": {metric_type: overflow_score},
    }
    tracker.save()

    (result_file,) = (tmp_path / "results" / "test-model").glob("results_*.json")
    saved_results = _strict_json_loads(result_file.read_text())["results"]
    assert saved_results == {"regular": {metric_type: finite_score}, "overflow": {metric_type: None}}
    assert tracker.results["results"]["overflow"][metric_type] == math.inf


def test_hub_result_exports_use_null_for_nonfinite_scores(tmp_path, monkeypatch):
    tracker = EvaluationTracker(output_dir=str(tmp_path), save_details=False, hub_results_org="test-org")
    tracker.general_config_logger.log_model_info(DummyModelConfig(model_name="test-model"))
    tracker.metrics_logger.metric_aggregated = {
        "task": {"perplexity": math.inf, "other": -math.inf, "stderr": math.nan, "accuracy": 0.75},
    }
    tracker.api = Mock()
    monkeypatch.setattr(tracker, "recreate_metadata_card", Mock())
    dataset = Mock()
    monkeypatch.setattr("lighteval.logging.evaluation_tracker.Dataset", dataset)

    tracker.push_results_to_hub("test-org/test-results", "results.json")
    tracker.push_to_hub("date", details={}, results_dict=tracker.results)

    expected = {"task": {"perplexity": None, "other": None, "stderr": None, "accuracy": 0.75}}
    direct_upload, full_upload = tracker.api.upload_file.call_args_list
    assert _strict_json_loads(direct_upload.kwargs["path_or_fileobj"])["results"] == expected
    assert _strict_json_loads(full_upload.kwargs["path_or_fileobj"].getvalue())["results"] == expected
    assert _strict_json_loads(dataset.from_dict.call_args.args[0]["results"][0]) == expected
    assert math.isnan(tracker.results["results"]["task"]["stderr"])
