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

import logging
from unittest.mock import Mock

import pytest

from lighteval.models.model_output import ModelResponse
from lighteval.tasks.multilingual.tasks.swiss_legal import metrics as swiss_legal
from lighteval.tasks.requests import Doc
from lighteval.tasks.tasks.mix_eval import main as mix_eval


@pytest.fixture(
    params=[swiss_legal.process_judge_response_freeform_gpt, mix_eval.process_judge_response_freeform_gpt],
    ids=["swiss-legal", "mixeval"],
)
def parse_verdict(request):
    return request.param


@pytest.mark.parametrize(
    ("verdict", "expected"),
    [("0", 0.0), ("1", 1.0), ("0.75", 0.75), ("1.0", 1.0), ("0.5", 0.5), ("0.0", 0.0)],
)
def test_freeform_score_notation(parse_verdict, verdict, expected, caplog):
    with caplog.at_level(logging.WARNING):
        score = parse_verdict(f"The answer matches the reference. The correctness score: [[{verdict}]].")

    assert score == expected
    assert not caplog.records


@pytest.mark.parametrize(
    "verdict", ["2", "1.2", "10", "1x2", "-1", "1.01", "0x5", "1.0000000000000001", "score", "0.5]oops"]
)
def test_invalid_freeform_verdict_is_reported(parse_verdict, verdict, caplog):
    with caplog.at_level(logging.WARNING):
        score = parse_verdict(f"The correctness score: [[{verdict}]]")

    assert score == 0
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.WARNING
    assert f"[[{verdict}]]" in caplog.records[0].getMessage()


@pytest.mark.parametrize(
    "response",
    ["No score was given.", "The correctness score: [1]", "The correctness score: 1.0", "Incomplete: [[0.5"],
)
def test_absent_freeform_verdict_stays_unscored(parse_verdict, response, caplog):
    with caplog.at_level(logging.WARNING):
        assert parse_verdict(response) == 0

    assert not caplog.records


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("[[0.2]] then [[0.9]]", 0.2),
        ("[[0.8]] then [[0.1]]", 0.8),
        ("[[1]] then [[0.5]]", 1.0),
        ("Format: [[score]] ... The correctness score: [[1]]", 1.0),
        ("[[0.5]oops]] then [[1]]", 1.0),
        ("[[0.75]] then [[1]]", 0.75),
    ],
)
def test_freeform_uses_first_numeric_verdict(parse_verdict, response, expected, caplog):
    with caplog.at_level(logging.WARNING):
        assert parse_verdict(response) == expected

    assert not caplog.records


@pytest.mark.parametrize("verdict", ["2", "1.2", "10"])
def test_first_numeric_verdict_out_of_range_is_reported(parse_verdict, verdict, caplog):
    with caplog.at_level(logging.WARNING):
        assert parse_verdict(f"[[{verdict}]] then [[1]]") == 0

    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.WARNING
    assert f"[[{verdict}]]" in caplog.records[0].getMessage()


@pytest.mark.parametrize(("caller", "scale"), [("translation", 100), ("lexam-oq", 100), ("mixeval-freeform", 1)])
@pytest.mark.parametrize(("verdict", "fraction"), [("1", 1.0), ("0.75", 0.75), ("2", 0.0), ("1.2", 0.0), ("0.5", 0.5)])
def test_freeform_metric_score_scale_and_average(monkeypatch, caller, scale, verdict, fraction):
    if caller == "translation":
        metric = swiss_legal.get_swiss_legal_translation_judge(
            judge_model_name="test-judge",
            short_judge_name="translation",
            system_style="codebook",
            judgment_style="deduction",
        )
        score_name = "translation"
    elif caller == "lexam-oq":
        metric = swiss_legal.get_lexam_oq_judge(judge_model_name="test-judge", short_judge_name="lexam")
        score_name = "lexam"
    else:
        metric = mix_eval.llm_judge_mixeval_freeform_gpt_judge
        score_name = "judge_score_gpt-3.5"

    judge = metric.sample_level_fn.judge
    judge_batch = Mock(return_value=[f"The correctness score: [[{verdict}]]", "The correctness score: [[0.5]]"])
    monkeypatch.setattr(judge, "_JudgeLM__lazy_load_client", lambda: judge_batch)
    doc = Doc(
        query="Question", choices=["Reference"], gold_index=0, specific={"source": "Source", "question": "Question"}
    )
    response = ModelResponse(text=["Candidate"])

    results = metric.compute_sample(responses=[response, response], docs=[doc, doc])

    expected = fraction * scale
    control = 0.5 * scale
    assert results == [{score_name: expected}, {score_name: control}]
    aggregate = metric.get_corpus_aggregations()[score_name]
    assert aggregate([result[score_name] for result in results]) == (expected + control) / 2
    judge_batch.assert_called_once()
