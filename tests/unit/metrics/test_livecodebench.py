import json
from unittest.mock import patch

from lighteval.metrics import apply_metric
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.requests import Doc
from lighteval.tasks.tasks.lcb import codegen_metrics, main


def test_scores_livecodebench_problems_in_one_batch():
    docs = [
        Doc(
            query="Return the given number.",
            choices=[""],
            gold_index=0,
            specific={"inputs": [str(i)], "outputs": [str(i)], "fn_name": None},
        )
        for i in range(2)
    ]
    responses = [
        ModelResponse(text=["```python\nprint(0)\n```", "```python\nprint(1)\n```"]),
        ModelResponse(text=["```python\nprint(1)\n```", "```python\nprint(1)\n```"]),
    ]

    def evaluate(samples, generations, **kwargs):
        results = {}
        for i, (sample, candidates) in enumerate(zip(samples, generations, strict=True)):
            expected = json.loads(sample["input_output"])["outputs"][0]
            results[i] = [[candidate.strip() == f"print({expected})"] for candidate in candidates]
        # A process pool can finish problems in any order.
        return dict(reversed(list(results.items())))

    with patch.object(codegen_metrics, "evaluate_generations", side_effect=evaluate) as execute:
        scores = apply_metric(responses, docs, [main.lcb_codegen_metric])

    assert scores == [{"codegen_pass@1:16": 0.5}, {"codegen_pass@1:16": 1.0}]
    execute.assert_called_once()


def test_empty_livecodebench_batch_does_not_execute_generations():
    with patch.object(codegen_metrics, "evaluate_generations") as execute:
        assert apply_metric([], [], [main.lcb_codegen_metric]) == []

    execute.assert_not_called()
