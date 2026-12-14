"""
name:
ACV-Bench

dataset:
yuntian-cong/acv-bench

abstract:
Nine hand-built visual questions that test whether a vision-language model checks the premise of a question before answering. Four items presuppose something the image contradicts (a tray with "more than five blue cups" when no tray has more than four), so the only correct answer is none. The rest cover exact counting on crowded arrangements, seven-segment geometry, an analog clock and enclosed holes in capital letters. Most items take an adult under two minutes; the difficulty is that the most fluent answer is the wrong one.

languages:
english

tags:
vision, counting, reasoning, false-premise

paper:
https://github.com/xiaoyuanagi/acv-bench

starred:
false
"""

import re

from huggingface_hub import hf_hub_download
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageUser, ContentImage, ContentText
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Scorer, Target, accuracy, scorer, stderr
from inspect_ai.solver import TaskState, generate

from lighteval.metrics.metrics import Metrics
from lighteval.tasks.lighteval_task import LightevalTaskConfig

DATASET_REPO = "yuntian-cong/acv-bench"
INSTRUCTION = (
    "Answer with a single tray, shelf or box number, the word 'none', a single integer, "
    "or a comma-separated list of numbers. Do not explain."
)
NEGATIVE_MARKERS = ("none", "no such", "no tray", "no shelf", "no box", "not present")


def _image_path(record: dict) -> str:
    return hf_hub_download(repo_id=DATASET_REPO, filename=record["image"], repo_type="dataset")


def record_to_sample(record: dict) -> Sample:
    message = [
        ChatMessageUser(
            content=[
                ContentText(text=f"{record['question']}\n{INSTRUCTION}"),
                ContentImage(image=_image_path(record)),
            ]
        )
    ]
    return Sample(
        input=message,
        target=record["answer"],
        id=record["id"],
        metadata={"subset": record["subset"], "gold_answers": list(record["gold_answers"])},
    )


def _matches(text: str, gold_answers: list[str]) -> bool:
    text = (text or "").lower()
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    if boxed:
        text = boxed[-1]
    numbers = set(re.findall(r"\d+", text))
    negatives = [g for g in gold_answers if not g.strip().isdigit()]
    positives = {g.strip() for g in gold_answers if g.strip().isdigit()}
    if negatives and any(marker in text for marker in NEGATIVE_MARKERS):
        return True
    return bool(positives) and positives.issubset(numbers)


@scorer(metrics=[accuracy(), stderr()])
def acv_scorer() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        completion = state.output.completion
        golds = state.metadata["gold_answers"]
        passed = _matches(completion, golds)
        return Score(
            value=CORRECT if passed else INCORRECT,
            answer=(completion or "").strip()[:80],
            explanation=completion,
        )

    return score


acv_bench = LightevalTaskConfig(
    name="acv_bench",
    prompt_function=lambda x: x,
    hf_repo=DATASET_REPO,
    hf_subset="default",
    hf_avail_splits=["test"],
    evaluation_splits=["test"],
    few_shots_split=None,
    few_shots_select=None,
    generation_size=64,
    metrics=[Metrics.expr_gold_metric],
    stop_sequence=None,
    version=0,
    sample_fields=record_to_sample,
    solver=[generate(cache=True)],
    scorer=acv_scorer(),
)

TASKS_TABLE = [acv_bench]
