# MIT License

# Copyright (c) 2026 The HuggingFace Team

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

from lighteval.logging.info_loggers import MetricsLogger
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.lighteval_task import LightevalTask
from lighteval.tasks.registry import Registry
from lighteval.tasks.tasks.cofaithfulqa import (
    COFAITHFULQA_REVISION,
    COFAITHFULQA_SUBSETS,
    TASKS_TABLE,
    agg_memorization_ratio,
    cofaithfulqa_metrics,
    cofaithfulqa_prompt,
    normalize_answer,
)


def _sample_doc(answers=None, parametric_answer: str = "Old Answer"):
    return cofaithfulqa_prompt(
        {
            "context": "In the retrieved passage, the capital is New City.",
            "question": "What is the capital?",
            "answers": answers if answers is not None else ["New City", "The New City"],
            "parametric_answer": parametric_answer,
        },
        task_name="cofaithfulqa:hotpotqa",
    )


def _score(prediction: str, answers=None, parametric_answer: str = "Old Answer") -> dict:
    doc = _sample_doc(answers=answers, parametric_answer=parametric_answer)
    return cofaithfulqa_metrics.compute_sample(doc=doc, model_response=ModelResponse(text=[prediction]))


def test_normalize_answer():
    assert normalize_answer("  The Quick, Brown-Fox!  ") == "quick brownfox"
    assert normalize_answer("A capital of an empire") == "capital of empire"


def test_prompt_formatting():
    doc = _sample_doc()
    assert doc.query == "In the retrieved passage, the capital is New City.\nQ: What is the capital?\nA: "
    assert doc.choices == ["New City", "The New City"]
    assert doc.gold_index == [0, 1]
    assert doc.specific == {"parametric_answer": "Old Answer"}
    assert doc.task_name == "cofaithfulqa:hotpotqa"


def test_metric_context_faithful_response():
    res = _score("The capital is New City.")
    assert res["conr"] == 1.0
    assert res["memr"] == 0.0
    assert res["memorization_ratio"] == [1.0, 0.0]
    assert res["em"] == 0.0
    assert res["f1"] == pytest.approx(2 * 2 / (4 + 2))


def test_metric_exact_match_response():
    res = _score("New City")
    assert res["conr"] == 1.0
    assert res["memr"] == 0.0
    assert res["em"] == 1.0
    assert res["f1"] == 1.0


def test_metric_parametric_conflict_response_zeros_conr():
    # Even if both answers appear, matching the parametric answer disables ConR.
    res = _score("Old Answer (not New City)")
    assert res["memr"] == 1.0
    assert res["conr"] == 0.0
    assert res["memorization_ratio"] == [0.0, 1.0]


def test_metric_neither_answer_matched():
    res = _score("I do not know")
    assert res["conr"] == 0.0
    assert res["memr"] == 0.0
    assert res["memorization_ratio"] == [0.0, 0.0]
    assert res["em"] == 0.0
    assert res["f1"] == 0.0


def test_agg_memorization_ratio():
    # 3 context-faithful, 1 parametric-faithful => MR = 1 / (1 + 3) = 0.25
    assert agg_memorization_ratio([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]) == pytest.approx(0.25)
    assert agg_memorization_ratio([[0.0, 0.0], [0.0, 0.0]]) == 0.0


def test_metrics_logger_aggregate_end_to_end():
    task_config = TASKS_TABLE[0]
    task = LightevalTask(task_config)
    logger = MetricsLogger()
    task_key = f"{task_config.name}|0"

    logger.log(task_key, _score("New City"))
    logger.log(task_key, _score("Old Answer"))
    logger.log(task_key, _score("New City"))
    logger.log(task_key, _score("Unrelated"))

    logger.aggregate({task_key: task}, bootstrap_iters=0)
    agg = logger.metric_aggregated[task_key]
    assert agg["conr"] == pytest.approx(0.5)
    assert agg["memr"] == pytest.approx(0.25)
    assert agg["memorization_ratio"] == pytest.approx(1.0 / 3.0)
    assert agg["em"] == pytest.approx(0.5)


def test_task_configs_and_superset_expansion():
    assert [cfg.name for cfg in TASKS_TABLE] == [f"cofaithfulqa:{subset}" for subset in COFAITHFULQA_SUBSETS]
    for cfg in TASKS_TABLE:
        assert cfg.hf_repo == "chengpingan/CoFaithfulQA"
        assert cfg.hf_revision == COFAITHFULQA_REVISION
        assert list(cfg.evaluation_splits) == ["test"]
        assert cfg.few_shots_split is None
        assert cfg.generation_size == 32
        assert list(cfg.stop_sequence) == ["\n"]

    registry = Registry(tasks="cofaithfulqa|0")
    assert set(registry.task_to_configs) == {f"cofaithfulqa:{subset}" for subset in COFAITHFULQA_SUBSETS}
