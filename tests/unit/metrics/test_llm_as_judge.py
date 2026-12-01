# MIT License
#
# Copyright (c) 2024 The HuggingFace Team

from types import SimpleNamespace
from unittest.mock import Mock

from lighteval.metrics.utils import llm_as_judge
from lighteval.metrics.utils.llm_as_judge import JudgeLM


def _judge_messages(question, answer, **kwargs):
    return [
        {"role": "system", "content": "Return a score."},
        {"role": "user", "content": f"{question}: {answer}"},
    ]


def test_evaluate_answer_sends_one_conversation_to_openai(monkeypatch):
    monkeypatch.setattr(llm_as_judge, "raise_if_package_not_available", lambda _: None)
    judge = JudgeLM(model="judge", templates=_judge_messages, process_judge_response=int, judge_backend="openai")
    judge.client = Mock()
    parse = judge.client.beta.chat.completions.parse
    parse.return_value = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed="7"))])

    score, prompt, response = judge.evaluate_answer("Question", "Answer")

    assert (score, prompt, response) == (7, _judge_messages("Question", "Answer"), "7")
    parse.assert_called_once()
    assert parse.call_args.kwargs["messages"] == prompt


def test_transformers_judge_returns_one_response_per_conversation():
    judge = JudgeLM(model="judge", templates=_judge_messages, process_judge_response=int, judge_backend="transformers")
    first_prompt = _judge_messages("Question", "First")
    second_prompt = _judge_messages("Question", "Second")
    judge.pipe = Mock(
        side_effect=[
            [{"generated_text": [*first_prompt, {"role": "assistant", "content": "7"}]}],
            [{"generated_text": [*second_prompt, {"role": "assistant", "content": "3"}]}],
        ]
    )

    scores, prompts, responses = judge.evaluate_answer_batch(
        ["Question", "Question"], ["First", "Second"], [None, None], [None, None]
    )

    assert scores == [7, 3]
    assert prompts == [first_prompt, second_prompt]
    assert responses == ["7", "3"]
    assert [call.args[0] for call in judge.pipe.call_args_list] == prompts
