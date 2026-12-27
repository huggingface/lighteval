# MIT License

import asyncio
from dataclasses import replace

import pytest
from inspect_ai.dataset import MemoryDataset
from inspect_ai.model import ChatMessageUser, ContentText, ModelName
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
        if limit is not None and limit > len(dataset):
            raise IndexError("limit exceeds split size")  # Inspect 0.3.140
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


@pytest.mark.parametrize(
    "duplicate", ["test question 1\n", [ChatMessageUser(content=[ContentText(text="test question 1")])]]
)
def test_inspect_skips_wrapped_duplicate(loaded_splits, duplicate):
    def record(row):
        sample = gsm8k.sample_fields(row)
        if sample.input == "test question 2":
            sample.input = duplicate
        return sample

    def format_example(sample):
        return sample.input if isinstance(sample.input, str) else sample.input[0].text

    config = replace(
        gsm8k, hf_avail_splits=["test"], num_fewshots=2, sample_fields=record, sample_to_fewshot=format_example
    )
    task = main_inspect.get_inspect_ai_task(config)
    examples = examples_for(task, task.dataset[1])
    assert set(examples.split("\n\n")) == {"test question 0", "test question 4"}


def test_inspect_replaces_overlapping_train_example(loaded_splits):
    def record(row):
        sample = gsm8k.sample_fields(row)
        sample.input = sample.input.replace("train question", "test question")
        return sample

    task = main_inspect.get_inspect_ai_task(replace(gsm8k, num_fewshots=2, sample_fields=record))
    for sample in task.dataset:
        examples = examples_for(task, sample)
        assert sample.input not in examples
        assert examples.count("ANSWER:") == 2


@pytest.mark.parametrize("strict_limit", [False, True])
def test_inspect_repeated_train_overlap(monkeypatch, strict_limit):
    def load_dataset(path, *, split, sample_fields, limit=None, **kwargs):
        # The first three shuffled training rows contain two copies of the scored question.
        questions = ["A", "D"] if split == "test" else ["A", " A ", "B", "C"]
        if strict_limit and limit is not None and limit > len(questions):
            raise IndexError("limit exceeds split size")
        return MemoryDataset([sample_fields({"question": q, "answer": "solution #### 0"}) for q in questions[:limit]])

    monkeypatch.setattr(main_inspect, "hf_dataset", load_dataset)
    config = replace(gsm8k, num_fewshots=2, sample_to_fewshot=lambda sample: sample.input)
    task = main_inspect.get_inspect_ai_task(config)

    assert examples_for(task, task.dataset[0]) == "B\n\nC"
    assert examples_for(task, task.dataset[1]) == "A\n\nB"


def test_inspect_held_out_split_fits_exactly(loaded_splits):
    task = main_inspect.get_inspect_ai_task(replace(gsm8k, num_fewshots=5))
    assert examples_for(task, task.dataset[0]).count("train question") == 5
