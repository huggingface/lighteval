from unittest.mock import Mock

import pytest

from lighteval.metrics.utils.llm_as_judge import JudgeLM


@pytest.fixture
def judge(monkeypatch):
    judge = JudgeLM("test", lambda **kw: kw, int, "openai")
    backend = Mock(return_value=["1", "0"])
    monkeypatch.setattr(judge, "_JudgeLM__lazy_load_client", lambda: backend)
    return judge, backend


def test_judge_keeps_per_sample_fields_aligned(judge):
    model, _ = judge
    scores, prompts, responses = model.evaluate_answer_batch(
        ["q1", "q2"], ["a1", "a2"], [None, None], ["g1", "g2"], context=["c1", "c2"]
    )
    assert scores == [1, 0]
    assert responses == ["1", "0"]
    assert prompts[1] == {"question": "q2", "answer": "a2", "options": None, "gold": "g2", "context": "c2"}


@pytest.mark.parametrize("field", ["answers", "options", "golds", "context"])
def test_misaligned_inputs_fail_before_inference(judge, field):
    model, backend = judge
    batch = {"questions": ["q1", "q2"], "answers": ["a1", "a2"], "options": [None, None], "golds": ["g1", "g2"]}
    batch[field] = [None]
    with pytest.raises(ValueError, match="length"):
        model.evaluate_answer_batch(**batch)
    backend.assert_not_called()


@pytest.mark.parametrize("responses", [["1"], ["1", "0", "1"]])
def test_misaligned_judgements_fail_before_scoring(judge, responses):
    model, backend = judge
    backend.return_value = responses
    model.process_judge_response = Mock()
    with pytest.raises(ValueError, match="responses"):
        model.evaluate_answer_batch(["q1", "q2"], ["a1", "a2"], [None, None], [None, None])
    model.process_judge_response.assert_not_called()
