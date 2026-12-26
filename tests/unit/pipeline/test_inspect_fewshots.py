# MIT License

import asyncio
from dataclasses import replace

import pytest
from inspect_ai.dataset import MemoryDataset
from inspect_ai.model import ChatMessageUser, ModelName
from inspect_ai.solver import TaskState

from lighteval import main_inspect
from lighteval.tasks.tasks.gsm8k import gsm8k


@pytest.fixture
def loaded_splits(monkeypatch):
    splits = []

    def load_dataset(path, *, name, split, sample_fields, shuffle=False, seed=None, limit=None):
        splits.append(split)
        row_ids = [0, 1, 2, 1, 4] if split == "test" else range(5)
        samples = [
            sample_fields({"question": f"{split} question {i}", "answer": f"solution {i} #### {i}"}) for i in row_ids
        ]
        dataset = MemoryDataset(samples)
        if shuffle:
            dataset.shuffle(seed=seed)
        return dataset[:limit]

    monkeypatch.setattr(main_inspect, "hf_dataset", load_dataset)
    return splits


def examples_for(task, sample):
    state = TaskState(
        model=ModelName("mockllm/model"),
        sample_id=1,
        epoch=1,
        input=sample.input,
        messages=[ChatMessageUser(content=sample.input)],
    )
    state = asyncio.run(task.solver[0](state, None))
    assert state.messages[0].role == "system"
    return state.messages[0].text


@pytest.mark.parametrize(("few_shots_split", "expected"), [(None, "train"), ("validation", "validation")])
def test_inspect_fewshots_use_held_out_split(loaded_splits, few_shots_split, expected):
    config = replace(
        gsm8k,
        hf_avail_splits=["train", "validation", "test"],
        few_shots_split=few_shots_split,
        num_fewshots=2,
        solver=list(gsm8k.solver),
    )
    task = main_inspect.get_inspect_ai_task(config)

    assert loaded_splits == ["test", expected]
    assert len(config.solver) == len(gsm8k.solver)
    for sample in task.dataset:
        examples = examples_for(task, sample)
        assert examples.count(f"{expected} question") == 2
        assert "test question" not in examples


@pytest.mark.parametrize("few_shots_split", [None, "test"])
def test_inspect_shared_split_excludes_current_example(loaded_splits, few_shots_split):
    config = replace(
        gsm8k,
        hf_avail_splits=["train", "test"] if few_shots_split else ["test"],
        few_shots_split=few_shots_split,
        num_fewshots=2,
        solver=list(gsm8k.solver),
    )
    task = main_inspect.get_inspect_ai_task(config)

    # The repeated question is still evaluated in both positions.
    assert [sample.input for sample in task.dataset] == [f"test question {i}" for i in [0, 1, 2, 1, 4]]
    for sample in task.dataset:
        examples = examples_for(task, sample)
        assert sample.input not in examples
        assert examples.count("ANSWER:") == 2
    assert loaded_splits == ["test"]


def test_inspect_shared_split_needs_enough_other_questions(loaded_splits):
    config = replace(gsm8k, hf_avail_splits=["test"], num_fewshots=4, solver=list(gsm8k.solver))
    with pytest.raises(ValueError, match="4 few-shot examples"):
        task = main_inspect.get_inspect_ai_task(config)
        examples_for(task, task.dataset[0])


def test_inspect_rejects_missing_fewshot_formatter(loaded_splits):
    config = replace(gsm8k, num_fewshots=2, sample_to_fewshot=None, solver=list(gsm8k.solver))
    with pytest.raises(ValueError, match="few-shot formatter"):
        main_inspect.get_inspect_ai_task(config)
    assert loaded_splits == ["test"]


def test_inspect_zero_shot_does_not_load_examples(loaded_splits):
    main_inspect.get_inspect_ai_task(gsm8k)
    assert loaded_splits == ["test"]
