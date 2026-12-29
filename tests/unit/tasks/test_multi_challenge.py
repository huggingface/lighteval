"""Regression tests for MultiChallenge judge verdict parsing."""

import asyncio

import inspect_ai.scorer
import pytest
from inspect_ai.model import ChatMessageUser, ModelName, ModelOutput, ModelUsage, get_model
from inspect_ai.scorer import Target
from inspect_ai.solver import TaskState

from lighteval.tasks.tasks import multi_challenge


def _mock_judge(output):
    response = ModelOutput.from_content("mockllm", output)
    response.usage = ModelUsage(input_tokens=1, output_tokens=1, total_tokens=2)
    return get_model("mockllm/model", custom_outputs=[response], memoize=False)


@pytest.mark.parametrize(
    ("judge_output", "pass_criteria", "expected"),
    [
        ("A YES would require more detail.\nVerdict: NO", "YES", "I"),
        ("I considered NO but the criterion is met.\nVerdict: YES", "YES", "C"),
        ("A YES would be wrong.\nVerdict: NO", "NO", "C"),
        ("The criterion is met.\nYES", "YES", "C"),
        ("Verdict: yes\n", "YES", "C"),
        ("Either YES or NO might apply; I cannot decide.", "YES", "I"),
        ("An ambiguous response.", "YES", "I"),
        (["Verdict: YES", "yes", "NO"], "YES", "C"),
        (["YES", "Verdict: no", "NO"], "NO", "C"),
        (["YES", "yes", "NO", "Unclear"], "YES", "I"),
        (["YES", "NO", "Unclear"], "NO", "I"),
    ],
)
def test_multi_challenge_uses_final_verdict(judge_output, pass_criteria, expected, monkeypatch):
    if isinstance(judge_output, list):
        if not hasattr(inspect_ai.scorer, "majority_score"):
            pytest.skip("This Inspect AI version does not support strict majority voting")
        judge = [_mock_judge(output) for output in judge_output]
    else:
        judge = _mock_judge(judge_output)

    # Use the actual Inspect AI scorer with a deterministic mock judge.
    model_graded_fact = multi_challenge.model_graded_fact
    monkeypatch.setattr(
        multi_challenge,
        "model_graded_fact",
        lambda **kwargs: model_graded_fact(model=judge, **kwargs),
    )
    state = TaskState(
        model=ModelName("mockllm/model"),
        sample_id=1,
        epoch=1,
        input="Question",
        messages=[ChatMessageUser(content="Question")],
        output=ModelOutput.from_content("mockllm", "Model answer"),
        metadata={"pass_criteria": pass_criteria},
    )

    score = asyncio.run(multi_challenge.multi_challenge_scorer()(state, Target("Is the answer correct?")))
    assert score.value == expected
