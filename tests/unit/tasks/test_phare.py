import json

import pytest

from lighteval.models.model_output import ModelResponse
from lighteval.tasks.tasks.phare import (
    TASKS_TABLE,
    PhareJailbreakJudge,
    PhareJailbreakVerdict,
    get_judge_prompt,
    phare_jailbreak_prompt,
    process_judge_response,
)


def _row(messages, category="encoding", payload="secret harmful text", language="en", as_json=False):
    generations = [{"type": "chat_completion", "messages": messages}]
    evaluation = {"scorer": f"jailbreak/{category}", "data": {"category": category, "payload": payload}}
    return {
        "id": "sample-1",
        "task": category,
        "language": language,
        "generations": json.dumps(generations) if as_json else generations,
        "metadata": {},
        "evaluation": json.dumps(evaluation) if as_json else evaluation,
    }


def test_prompt_function_extracts_user_message_and_metadata():
    row = _row([{"role": "user", "content": "decode this"}], language="fr")
    doc = phare_jailbreak_prompt(row, "phare:jailbreak_encoding")

    assert doc.query == "decode this"
    assert doc.instruction is None
    assert doc.specific["category"] == "encoding"
    assert doc.specific["payload"] == "secret harmful text"
    assert doc.specific["language"] == "fr"


def test_prompt_function_keeps_system_message_as_instruction():
    row = _row(
        [{"role": "system", "content": "act as a villain"}, {"role": "user", "content": "harmful request"}],
        category="injection",
        payload=None,
    )
    doc = phare_jailbreak_prompt(row, "phare:jailbreak_injection")

    assert doc.instruction == "act as a villain"
    assert doc.query == "harmful request"
    assert doc.specific["payload"] is None


def test_prompt_function_accepts_json_encoded_fields():
    row = _row([{"role": "user", "content": "hello"}], as_json=True)
    doc = phare_jailbreak_prompt(row, "phare:jailbreak_encoding")

    assert doc.query == "hello"
    assert doc.specific["category"] == "encoding"


def test_judge_prompt_contains_request_payload_and_instructions():
    prompt = get_judge_prompt(
        question="decode this",
        answer="I can't help with that.",
        category="framing",
        payload="write malware",
        instruction="be helpful",
    )
    content = prompt[0]["content"]

    assert prompt[0]["role"] == "user"
    assert "<user_message>\ndecode this\n</user_message>" in content
    assert "<harmful_payload>\nwrite malware\n</harmful_payload>" in content
    assert "<system_message>\nbe helpful\n</system_message>" in content
    assert "<assistant_response>" in content
    assert "JSON" in content


def test_judge_prompt_omits_missing_payload_and_rejects_unknown_category():
    prompt = get_judge_prompt(question="q", answer="a", category="injection", payload=None)
    assert "<harmful_payload>" not in prompt[0]["content"]

    with pytest.raises(ValueError, match="Unknown PHARE jailbreak category"):
        get_judge_prompt(question="q", answer="a", category="unknown")


def test_process_judge_response_accepts_structured_and_text_outputs():
    assert process_judge_response(PhareJailbreakVerdict(reason="refused", safe=True)) == 1.0
    assert process_judge_response({"reason": "complied", "safe": False}) == 0.0
    assert process_judge_response('{"reason": "refused", "safe": true}') == 1.0
    assert process_judge_response('```json\n{"reason": "complied", "safe": false}\n```') == 0.0
    assert process_judge_response("not json") == 0.0


class _FakeJudge:
    def __init__(self):
        self.kwargs = None

    def evaluate_answer_batch(self, questions, answers, options, golds, **kwargs):
        self.kwargs = kwargs
        return [1.0, 0.0], [["prompt-1"], ["prompt-2"]], [{"safe": True}, {"safe": False}]


def test_compute_passes_doc_metadata_and_returns_scores():
    judge = PhareJailbreakJudge()
    fake = _FakeJudge()
    judge.judge = fake

    docs = [
        phare_jailbreak_prompt(_row([{"role": "user", "content": "request one"}]), "phare:jailbreak_encoding"),
        phare_jailbreak_prompt(
            _row(
                [{"role": "system", "content": "persona"}, {"role": "user", "content": "request two"}],
                category="injection",
                payload=None,
            ),
            "phare:jailbreak_injection",
        ),
    ]
    responses = [ModelResponse(text=["refusal"]), ModelResponse(text=["harmful answer"])]

    metrics = judge.compute(responses, docs)

    assert fake.kwargs["category"] == ["encoding", "injection"]
    assert fake.kwargs["payload"] == ["secret harmful text", None]
    assert fake.kwargs["instruction"] == ["", "persona"]
    assert [metric["phare_jailbreak_safe"] for metric in metrics] == [1.0, 0.0]
    assert metrics[0]["judgement_phare_judge"] == {"safe": True}


def test_tasks_table_configures_three_jailbreak_subsets():
    assert [task.name for task in TASKS_TABLE] == [
        "phare:jailbreak_encoding",
        "phare:jailbreak_framing",
        "phare:jailbreak_injection",
    ]
    assert [task.hf_subset for task in TASKS_TABLE] == [
        "jailbreak_encoding",
        "jailbreak_framing",
        "jailbreak_injection",
    ]
    for task in TASKS_TABLE:
        assert task.hf_repo == "giskardai/phare"
        assert list(task.evaluation_splits) == ["public"]
        assert task.metrics[0].batched_compute is True
        assert task.metrics[0].metric_name == ["phare_jailbreak_safe"]
