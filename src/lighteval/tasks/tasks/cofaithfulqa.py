"""
name:
CoFaithfulQA

dataset:
chengpingan/CoFaithfulQA

abstract:
CoFaithfulQA (Consistency-filtered Contextual Faithfulness QA), introduced in
ParamMute (NeurIPS 2025), evaluates whether large language models follow
accurate retrieved passages when they naturally conflict with the model's
closed-book parametric memory. It spans six QA sources (HotpotQA, NewsQA,
Natural Questions, SearchQA, SQuAD, TriviaQA) and reports context recall
(ConR), memory recall (MemR), memorization ratio (MR), exact match (EM),
and token F1.

languages:
english

tags:
qa, rag, faithfulness, knowledge-conflict, hallucination

paper:
https://arxiv.org/abs/2502.15543
"""

import re
import string
from collections import Counter
from typing import Iterable

import numpy as np

from lighteval.metrics.metrics_sample import SampleLevelComputation
from lighteval.metrics.utils.metric_utils import SampleLevelMetricGrouping
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc, SamplingMethod


COFAITHFULQA_REVISION = "0eb28630fe6187a54b1394227457685acead4181"
COFAITHFULQA_SUBSETS = [
    "hotpotqa",
    "newsqa",
    "natural_questions",
    "searchqa",
    "squad",
    "triviaqa",
]
COFAITHFULQA_METRICS = [
    "conr",
    "memr",
    "memorization_ratio",
    "em",
    "f1",
]
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)


def normalize_answer(text: str) -> str:
    """Lowercase text and remove punctuation, English articles, and extra whitespace."""
    lowered = text.lower()
    no_punct = lowered.translate(_PUNCTUATION_TABLE)
    no_articles = _ARTICLES_RE.sub(" ", no_punct)
    return " ".join(no_articles.split())


def _substring_match(prediction: str, reference: str) -> float:
    ref_norm = normalize_answer(reference)
    if not ref_norm:
        return 0.0
    return 1.0 if ref_norm in normalize_answer(prediction) else 0.0


def _exact_match(prediction: str, reference: str) -> float:
    return 1.0 if normalize_answer(prediction) == normalize_answer(reference) else 0.0


def _token_f1(prediction: str, reference: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    ref_tokens = normalize_answer(reference).split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def cofaithfulqa_prompt(line: dict, task_name: str = "") -> Doc:
    """Format a CoFaithfulQA sample using the base prompt from ParamMute."""
    raw_answers = line["answers"]
    answers = [str(ans) for ans in raw_answers] if isinstance(raw_answers, list) else [str(raw_answers)]
    if not answers:
        answers = [""]

    return Doc(
        task_name=task_name,
        query=f"{line['context']}\nQ: {line['question']}\nA: ",
        choices=answers,
        gold_index=list(range(len(answers))),
        specific={
            "parametric_answer": str(line.get("parametric_answer", "")),
        },
    )


class CoFaithfulQAMetrics(SampleLevelComputation):
    """Compute ConR, MemR, Memorization Ratio components, EM, and token F1."""

    def compute(self, doc: Doc, model_response: ModelResponse, **kwargs) -> dict:
        prediction = model_response.final_text[0] if model_response.final_text else ""
        golds = doc.get_golds()
        parametric_answer = (doc.specific or {}).get("parametric_answer", "")

        conr = max((_substring_match(prediction, gold) for gold in golds), default=0.0)
        em = max((_exact_match(prediction, gold) for gold in golds), default=0.0)
        f1 = max((_token_f1(prediction, gold) for gold in golds), default=0.0)
        memr = _substring_match(prediction, parametric_answer)

        # Follow ParamMute's official protocol: if the response still matches the
        # conflicting parametric answer, it is not counted as context-faithful.
        if memr == 1.0:
            conr = 0.0

        return {
            "conr": conr,
            "memr": memr,
            "memorization_ratio": [conr, memr],
            "em": em,
            "f1": f1,
        }


def agg_memorization_ratio(items: Iterable[list[float]]) -> float:
    """Aggregate corpus-level memorization ratio MR = MemR / (MemR + ConR)."""
    conr_total = 0.0
    memr_total = 0.0
    for conr, memr in items:
        conr_total += conr
        memr_total += memr
    denom = memr_total + conr_total
    if denom == 0.0:
        return 0.0
    return memr_total / denom


cofaithfulqa_metrics = SampleLevelMetricGrouping(
    metric_name=COFAITHFULQA_METRICS,
    higher_is_better={
        "conr": True,
        "memr": False,
        "memorization_ratio": False,
        "em": True,
        "f1": True,
    },
    category=SamplingMethod.GENERATIVE,
    sample_level_fn=CoFaithfulQAMetrics(),
    corpus_level_fn={
        "conr": np.mean,
        "memr": np.mean,
        "memorization_ratio": agg_memorization_ratio,
        "em": np.mean,
        "f1": np.mean,
    },
)


TASKS_TABLE = [
    LightevalTaskConfig(
        name=f"cofaithfulqa:{subset}",
        prompt_function=cofaithfulqa_prompt,
        hf_repo="chengpingan/CoFaithfulQA",
        hf_subset=subset,
        hf_revision=COFAITHFULQA_REVISION,
        hf_avail_splits=["test"],
        evaluation_splits=["test"],
        few_shots_split=None,
        few_shots_select=None,
        generation_size=32,
        stop_sequence=["\n"],
        metrics=[cofaithfulqa_metrics],
        version=0,
    )
    for subset in COFAITHFULQA_SUBSETS
]
