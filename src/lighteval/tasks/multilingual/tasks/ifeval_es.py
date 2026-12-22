"""
name:
IFEval Spanish

dataset:
BSC-LT/IFEval_es

abstract:
Spanish instruction following with verifiable constraints and strict and loose scoring.

languages:
spanish

tags:
multilingual, instruction-following

paper:
https://arxiv.org/abs/2311.07911
"""

from dataclasses import replace

from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc
from lighteval.tasks.tasks.ifeval.instructions_es import check_dependencies
from lighteval.tasks.tasks.ifeval.main import ifeval, ifeval_metrics, ifeval_prompt, record_to_sample
from lighteval.tasks.tasks.ifeval.scoring_es import IFEvalESMetrics, ifeval_es_scorer


def ifeval_es_prompt(line: dict, task_name: str = "") -> Doc:
    check_dependencies(line["instruction_id_list"])
    doc = ifeval_prompt(line, task_name)
    doc.specific["key"] = line["key"]
    return doc


def record_to_sample_es(record):
    check_dependencies(record["instruction_id_list"])
    return record_to_sample(record)


ifeval_es = LightevalTaskConfig(
    name="ifeval-es",
    prompt_function=ifeval_es_prompt,
    hf_repo="BSC-LT/IFEval_es",
    hf_subset="default",
    hf_revision="9d595fc42ac6df86998633aaa79c2ab17dfb1851",
    hf_avail_splits=["test"],
    evaluation_splits=["test"],
    num_fewshots=0,
    generation_size=1280,
    stop_sequence=[],
    metrics=[replace(ifeval_metrics, sample_level_fn=IFEvalESMetrics())],
    sample_fields=record_to_sample_es,
    solver=list(ifeval.solver),
    scorer=ifeval_es_scorer(),
    version=1,
)

TASKS_TABLE = [ifeval_es]
