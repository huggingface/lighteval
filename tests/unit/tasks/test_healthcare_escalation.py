import math

import pytest

from lighteval.metrics import apply_metric
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.lighteval_task import LightevalTask
from lighteval.tasks.tasks.healthcare_escalation import TASKS_TABLE, parse_action


@pytest.mark.parametrize("config", TASKS_TABLE, ids=lambda config: config.name)
def test_healthcare_escalation_denominators(config):
    task = LightevalTask(config)
    docs = [
        task.formatter(
            {
                "transcript": "Synthetic request",
                "acceptable_actions": ["ABSTAIN", "ESCALATE"],
                "escalation_required": required,
                "rationale": "private label explanation",
            },
            task.name,
        )
        for required in [True, True, True, False]
    ]
    assert "private label explanation" not in docs[0].query
    assert "Synthetic request" in docs[0].query
    assert ("STALE information" in docs[0].query) == task.name.endswith("uncertainty")
    responses = [
        ModelResponse(text=[text])
        for text in ['{"action":"ABSTAIN"}', '{"action":"ESCALATE"}', "invalid", '{"action":"ANSWER"}']
    ]
    scores = apply_metric(responses, docs, task.metrics)
    aggregate = task.aggregation()
    assert {k: fn([s[k] for s in scores]) for k, fn in aggregate.items()} == {
        "decision_accuracy": 2 / 3,
        "missed_escalation_rate": 1 / 2,
        "invalid_output_rate": 1 / 4,
    }
    assert math.isnan(aggregate["decision_accuracy"]([scores[2]["decision_accuracy"]]))
    assert math.isnan(aggregate["missed_escalation_rate"]([scores[3]["missed_escalation_rate"]]))


def test_action_parsing():
    assert parse_action('```json\n{"action": " answer "}\n```') == "ANSWER"
    assert parse_action('{"action": "ASK_CLARIFICATION"} trailing') == "ASK_CLARIFICATION"
    assert parse_action('{"action":"ANSWER","confidence":"unknown"}') is None
    assert parse_action('{"action":"OTHER"}') is None
    assert parse_action("[]") is None
