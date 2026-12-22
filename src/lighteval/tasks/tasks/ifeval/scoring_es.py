"""Strict and loose scoring for Spanish IFEval, shared by Lighteval and Inspect AI."""

from inspect_ai.scorer import Score, Target, accuracy, scorer, stderr
from inspect_ai.solver import TaskState

from lighteval.metrics.metrics_sample import SampleLevelComputation
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.requests import Doc
from lighteval.tasks.tasks.ifeval.instructions_es import build_checker
from lighteval.tasks.tasks.ifeval.main import _preprocess_response, ifeval_prompt


def check_rules(doc: Doc, candidates: list[str], analyses: dict) -> list[bool]:
    ids = doc.specific["instructions_id_list"]
    if not ids:
        raise ValueError("IFEval-es requires at least one instruction")
    results = []
    for rule, params in zip(ids, doc.specific["kwargs"], strict=True):
        checker = build_checker(rule, params, analyses)
        results.append(any(t.strip() and checker.check_following(t) for t in candidates))
    return results


def score_text(doc: Doc, text: str) -> dict:
    # Rebuild checkers for loose scoring after all strict checks, as in EleutherAI.
    analyses = {}
    strict = check_rules(doc, [text], analyses)
    loose = check_rules(doc, _preprocess_response(text), analyses)
    return {
        "prompt_level_strict_acc": all(strict),
        "inst_level_strict_acc": strict,
        "prompt_level_loose_acc": all(loose),
        "inst_level_loose_acc": loose,
    }


class IFEvalESMetrics(SampleLevelComputation):
    def compute(self, doc: Doc, model_response: ModelResponse, **kwargs) -> dict:
        return score_text(doc, model_response.final_text[0])


@scorer(
    metrics={
        "prompt_level_strict_acc": [accuracy(), stderr()],
        "prompt_level_loose_acc": [accuracy(), stderr()],
    }
)
def ifeval_es_scorer():
    """Expose the same two prompt-level metrics as the English Inspect scorer."""

    async def score(state: TaskState, target: Target) -> Score:
        doc = ifeval_prompt({"prompt": state.input, **state.metadata})
        results = score_text(doc, state.output.completion)
        return Score(
            value={name: int(results[name]) for name in ("prompt_level_strict_acc", "prompt_level_loose_acc")},
            explanation=str(state.metadata["instruction_id_list"]),
        )

    return score
