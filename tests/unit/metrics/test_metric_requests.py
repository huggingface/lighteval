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

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from lighteval.metrics import apply_metric
from lighteval.metrics.dynamic_metrics import LogLikelihoodAccMetric, NormalizedMultiChoiceProbMetric
from lighteval.metrics.metrics import Metrics
from lighteval.metrics.normalizations import LogProbPMINorm
from lighteval.metrics.utils.metric_utils import Metric
from lighteval.models.model_output import ModelResponse
from lighteval.models.transformers.transformers_model import TransformersModel
from lighteval.pipeline import ParallelismManager, Pipeline, PipelineParameters
from lighteval.tasks.lighteval_task import LightevalTask, LightevalTaskConfig
from lighteval.tasks.prompt_manager import PromptManager
from lighteval.tasks.registry import Registry
from lighteval.tasks.requests import Doc, SamplingMethod
from lighteval.tasks.tasks.xstory_cloze import xstory_cloze_en
from lighteval.utils.cache_management import SampleCache, cached
from tests.utils import FakeModel, FakeModelConfig, fake_evaluate_task


# Doesn't matter as won't be used
def dummy_prompt_fc(line, task_name: str = ""):
    return Doc(
        task_name=task_name,
        query=line["input_sentence_1"],
        unconditioned_query="",
        gold_index=0,
        choices=["Hello", "World"],
    )


def get_pmi_task(metrics: list[Metric]):
    config = LightevalTaskConfig(
        name="pmi_test_task",
        metrics=metrics,
        prompt_function=dummy_prompt_fc,
        hf_repo=xstory_cloze_en.hf_repo,
        hf_subset=xstory_cloze_en.hf_subset,
        evaluation_splits=xstory_cloze_en.evaluation_splits,
    )
    # This is manually edited when updating the config and in the post init function
    #  - we need to get a more homogeneous system for naming...
    config.full_name = "pmi_test_task|0"
    return config


def test_pmi_request():
    """
    Test that the PMI requests are correctly routed and computed
    """
    fake_model = FakeModel(
        loglikelihood_responses=[
            ModelResponse(
                logprobs=[0.9, 0.2, 0.85, 0.1],
                argmax_logits_eq_gold=[True, False, True, False],
                output_tokens=[[0]],
                input_tokens=[0],
            ),
        ]
    )

    metric = LogLikelihoodAccMetric(normalization=LogProbPMINorm())
    pmi_test_config = get_pmi_task(metrics=[metric])
    task = LightevalTask(pmi_test_config)
    evaluation = fake_evaluate_task(task, fake_model, max_samples=1)
    results = evaluation["results"]["pmi_test_task:0"]
    # Correct choice after norm should be the second one so 0 acc
    assert results[metric.metric_name] == 0


def test_pmi_request_with_logprob_metric():
    """
    Test that the PMI requests are correctly routed and computed, this ensures
    that metrics categories producing same requests are handled correctly
    """
    fake_model = FakeModel(
        loglikelihood_responses=[
            ModelResponse(
                logprobs=[0.9, 0.2, 0.85, 0.1],
                argmax_logits_eq_gold=[True, False, True, False],
                output_tokens=[[0]],
                input_tokens=[0],
            ),
        ]
    )

    metrics = [LogLikelihoodAccMetric(normalization=LogProbPMINorm()), LogLikelihoodAccMetric(normalization=None)]
    pmi_test_config = get_pmi_task(metrics=metrics)
    task = LightevalTask(pmi_test_config)
    result = fake_evaluate_task(task, fake_model, max_samples=1)["results"]["pmi_test_task:0"]
    # Correct choice after norm should be the second one so 0 acc
    assert result[metrics[0].metric_name] == 0
    assert result[metrics[1].metric_name] == 1


def test_pmi_request_with_generative_metric():
    """
    Test that the PMI requests are correctly routed even with other metrics to compute
    This is mostly that results are mutated in place, which can quickly backfire if we don't
    do it in correct order (this got actually fixed in the past but we'll keep the test for now)
    """
    fake_model = FakeModel(
        loglikelihood_responses=[
            ModelResponse(
                logprobs=[0.9, 0.2, 0.85, 0.1],
                argmax_logits_eq_gold=[True, False, True, False],
                output_tokens=[[0]],
                input_tokens=[0],
            ),
        ],
        greedy_until_responses=[
            ModelResponse(
                text=["Hello"],
                output_tokens=[[0]],
                input_tokens=[0],
            )
        ],
    )

    metrics = [LogLikelihoodAccMetric(normalization=LogProbPMINorm()), Metrics.exact_match.value]
    pmi_test_config = get_pmi_task(metrics=metrics)
    task = LightevalTask(pmi_test_config)
    results = fake_evaluate_task(task, fake_model, max_samples=1)["results"]["pmi_test_task:0"]
    assert results[metrics[0].metric_name] == 0
    assert results[metrics[1].metric_name] == 1


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("probability_only", [False, True])
def test_pipeline_requests_missing_pmi_scores(is_async, probability_only):
    raw = LogLikelihoodAccMetric()
    pmi = LogLikelihoodAccMetric(LogProbPMINorm())
    probability = NormalizedMultiChoiceProbMetric(LogProbPMINorm())
    metrics = [probability] if probability_only else [raw, pmi, probability]
    docs = [
        Doc(id="0", task_name="raw", query="Q", unconditioned_query="A:", choices=["A", "B"], gold_index=0),
        Doc(
            id="1",
            task_name="pmi",
            query="Question",
            instruction="Pick one",
            fewshot_samples=[Doc(query="Demo", choices=["A"], gold_index=0)],
            unconditioned_query="Answer:",
            choices=["A", "B"],
            gold_index=1,
        ),
        Doc(id="2", task_name="pmi", query="Precomputed", choices=["A", "B"], gold_index=1),
        Doc(id="3", task_name="pmi", query="Packed", choices=["A", "B"], gold_index=1),
        Doc(id="4", task_name="pmi", query="Both", choices=["A", "B"], gold_index=1),
    ]
    raw_response = ModelResponse(logprobs=[-1.0, -2.0])
    precomputed = ModelResponse(logprobs=[-1.0, -2.0], unconditioned_logprobs=[-0.5, -3.0])
    packed = ModelResponse(logprobs=[-1.0, -2.0, -0.5, -3.0])
    # Conflicting extra scores would flip the winner if they overrode the legacy packed scores.
    both = ModelResponse(logprobs=packed.logprobs, unconditioned_logprobs=[-3.0, -0.5])
    method = AsyncMock if is_async else Mock
    score = method(
        side_effect=[[raw_response, raw_response, precomputed, packed, both], [ModelResponse(logprobs=[-0.5, -3.0])]]
    )
    pipeline = Pipeline.__new__(Pipeline)
    pipeline.model = SimpleNamespace(is_async=is_async, loglikelihood=score, cleanup=Mock())
    pipeline.tasks_dict = {
        "raw": SimpleNamespace(metrics=[raw]),
        "pmi": SimpleNamespace(metrics=metrics),
    }
    pipeline.sampling_docs = {SamplingMethod.LOGPROBS: docs}

    plain, *responses = pipeline._run_model()[SamplingMethod.LOGPROBS]
    for scores in apply_metric(responses=responses, docs=docs[1:], metrics=metrics):
        if not probability_only:
            assert scores[raw.metric_name] == 0
            assert scores[pmi.metric_name] == 1
        assert scores[probability.metric_name] == pytest.approx(0.817574476)
    assert plain.unconditioned_logprobs is None
    assert responses[0].logprobs == [-1.0, -2.0]
    assert responses[0].unconditioned_logprobs == [-0.5, -3.0]
    assert score.call_count == 2
    (baseline,) = score.call_args.args[0]
    assert baseline.query == "Answer:" and baseline.choices == docs[1].choices
    assert baseline.instruction is None and not baseline.fewshot_samples
    assert baseline.id != docs[1].id


def test_pipeline_reuses_cached_pmi_baselines(tmp_path, monkeypatch):
    calls = []

    class CachedModel(FakeModel):
        def __init__(self):
            self.config = FakeModelConfig(cache_dir=str(tmp_path))
            self._cache = SampleCache(self.config)

        @cached(SamplingMethod.LOGPROBS)
        def loglikelihood(self, docs):
            calls.append(len(docs))
            responses = []
            for doc in docs:
                scores = {"": [-0.5, -3.0], "Changed": [-3.0, -0.5]}.get(doc.query, [-1.0, -2.0])
                if doc.choices[0] == "World":
                    scores.reverse()
                responses.append(ModelResponse(logprobs=scores))
            return responses

    metric = LogLikelihoodAccMetric(LogProbPMINorm())
    config = get_pmi_task([metric])
    data = {split: [{"input_sentence_1": str(i)} for i in range(3)] for split in config.evaluation_splits}
    monkeypatch.setattr(Registry, "load_all_task_configs", lambda **kwargs: {config.name: config})
    monkeypatch.setattr(LightevalTask, "download_dataset_worker", staticmethod(lambda task: data))

    for prompt, expected in [("", [0, 0, 1]), ("", [0, 0, 1]), ("Changed", [1, 0, 1])]:
        pipeline = Pipeline(
            tasks=config.full_name,
            pipeline_parameters=PipelineParameters(launcher_type=ParallelismManager.NONE),
            evaluation_tracker=Mock(),
            model=CachedModel(),
        )
        docs = pipeline.sampling_docs[SamplingMethod.LOGPROBS]
        docs[0].unconditioned_query = prompt
        docs[2].choices.reverse()
        pipeline._compute_metrics(pipeline._run_model())
        results = pipeline.evaluation_tracker.metrics_logger.log.call_args_list
        assert [call.args[1][metric.metric_name] for call in results] == expected

    # Three questions share two ordered baselines. Replay needs no inference. One edit needs one new baseline.
    assert calls == [3, 2, 1]


def single_pmi_pipeline(model, doc):
    pipeline = Pipeline.__new__(Pipeline)
    pipeline.model = model
    pipeline.tasks_dict = {doc.task_name: SimpleNamespace(metrics=[LogLikelihoodAccMetric(LogProbPMINorm())])}
    pipeline.sampling_docs = {SamplingMethod.LOGPROBS: [doc]}
    return pipeline


@pytest.mark.parametrize("bad_scores", ["conditioned", "precomputed", "baseline"])
def test_pipeline_rejects_wrong_pmi_score_counts(bad_scores):
    doc = dummy_prompt_fc({"input_sentence_1": "Q"}, "mc")
    response = ModelResponse(
        logprobs=[-1.0] if bad_scores == "conditioned" else [-1.0, -2.0],
        unconditioned_logprobs=[-1.0] if bad_scores == "precomputed" else None,
    )
    model = Mock(is_async=False)
    model.loglikelihood.side_effect = [[response], [ModelResponse(logprobs=[-1.0])]]
    with pytest.raises(ValueError, match="PMI"):
        single_pmi_pipeline(model, doc)._run_model()
    assert model.loglikelihood.call_count == (2 if bad_scores == "baseline" else 1)
    model.cleanup.assert_called_once_with()


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("failure_stage", ["validation", "baseline_call"])
@pytest.mark.parametrize("cleanup_error", [None, RuntimeError("cleanup failed"), asyncio.CancelledError()])
def test_pipeline_cleans_up_model_on_pmi_failure(is_async, failure_stage, cleanup_error):
    doc = Doc(
        task_name="mc",
        query="Q",
        unconditioned_query=None if failure_stage == "validation" else "Answer:",
        choices=["A", "B"],
        gold_index=0,
    )
    method = AsyncMock if is_async else Mock
    effects = [[ModelResponse(logprobs=[-1.0, -2.0])]]
    if failure_stage == "baseline_call":
        effects.append(RuntimeError("baseline inference failed"))
    score = method(side_effect=effects)
    cleanup = Mock(side_effect=cleanup_error)
    model = SimpleNamespace(is_async=is_async, loglikelihood=score, cleanup=cleanup)
    expected_exc = ValueError if failure_stage == "validation" else RuntimeError
    expected_msg = "unconditioned_query" if failure_stage == "validation" else "baseline inference failed"
    with pytest.raises(expected_exc, match=expected_msg):
        single_pmi_pipeline(model, doc)._run_model()
    cleanup.assert_called_once_with()
    assert score.call_count == (2 if failure_stage == "baseline_call" else 1)


def test_pipeline_propagates_cleanup_error_on_healthy_run():
    doc = Doc(task_name="mc", query="Q", unconditioned_query="Answer:", choices=["A", "B"], gold_index=0)
    score = Mock(side_effect=[[ModelResponse(logprobs=[-1.0, -2.0])], [ModelResponse(logprobs=[-0.5, -3.0])]])
    cleanup = Mock(side_effect=RuntimeError("cleanup failed"))
    model = SimpleNamespace(is_async=False, loglikelihood=score, cleanup=cleanup)
    with pytest.raises(RuntimeError, match="cleanup failed"):
        single_pmi_pipeline(model, doc)._run_model()
    cleanup.assert_called_once_with()


@pytest.mark.parametrize(
    "query, bos, n, window, error",
    [
        (None, False, 1, 8, "unconditioned_query"),
        ("", False, 1, 8, "prefix"),
        ("eos", False, 1, 8, "prefix"),
        ("", True, 1, 8, None),
        ("z", False, 7, 8, None),
        ("x y z", False, 7, 8, "max_length"),
        ("x y z", False, 7, 10, None),
        ("x y z", False, 8, 8, "max_length"),
    ],
)
def test_pipeline_checks_pmi_baseline_tokens(query, bos, n, window, error):
    vocab = {token: i for i, token in enumerate("pad bos eos unk q x y z a b".split())}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="unk"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.post_processor = processors.TemplateProcessing(single="bos $A", special_tokens=[("bos", vocab["bos"])])

    class Tiny(TransformersModel):
        def __init__(self):
            self._device = "cpu"
            self._max_length = window
            self._add_special_tokens = bos
            self._tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=tok, bos_token="bos", pad_token="pad", eos_token="eos"
            )
            self.prompt_manager = PromptManager()
            self.pairwise_tokenization = True
            self.config = SimpleNamespace(batch_size=16)
            self.accelerator = None
            self.calls = 0

        def model(self, inputs):
            self.calls += 1
            logits = torch.zeros((*inputs.shape, len(vocab)), dtype=torch.float64)
            # At window 8, left truncation would remove x for only the long choice and flip the winner.
            seen_x = (inputs == vocab["x"]).cumsum(1) > 0
            seen_q = (inputs == vocab["q"]).cumsum(1) > 0
            logits[:, :, vocab["b"]] = 3 * seen_x + seen_q
            return SimpleNamespace(logits=logits)

        def cleanup(self):
            pass

    doc = Doc(task_name="mc", query="q", unconditioned_query=query, choices=["a", " ".join(["b"] * n)], gold_index=0)
    pipeline = single_pmi_pipeline(Tiny(), doc)
    if error:
        with pytest.raises(ValueError, match=error):
            pipeline._run_model()
        assert pipeline.model.calls == 1
    else:
        responses = pipeline._run_model()[SamplingMethod.LOGPROBS]
        assert pipeline.model.calls == 2
        if window == 10:
            metrics = [LogLikelihoodAccMetric(LogProbPMINorm()), NormalizedMultiChoiceProbMetric(LogProbPMINorm())]
            (scores,) = apply_metric(responses=responses, docs=[doc], metrics=metrics)
            assert scores[metrics[0].metric_name] == 1
            assert scores[metrics[1].metric_name] == pytest.approx(0.999805611)
