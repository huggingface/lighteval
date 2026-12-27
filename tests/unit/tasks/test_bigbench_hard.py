# MIT License

# Copyright (c) 2024 The HuggingFace Team

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from collections import Counter
from copy import deepcopy
from string import ascii_uppercase

from lighteval.tasks.tasks.bigbench_hard import TASKS_TABLE


SHUFFLED_TASKS = {"bigbench_hard:date_understanding", "bigbench_hard:temporal_sequences"}


def make_row(index: int, num_choices: int = 4, target_idx: int = 0) -> dict:
    return {
        "input": f"Question {index}",
        "choices": [f"choice {i}" for i in range(num_choices)],
        "target_idx": target_idx,
    }


def displayed_choices(doc) -> list[str]:
    options = {}
    for line in doc.query.splitlines():
        if len(line) > 3 and line[0] in ascii_uppercase and line[1:3] == ". ":
            options[line[0]] = line[3:]
    return [options[letter] for letter in doc.choices]


def test_reported_subsets_shuffle_gold_away_from_a():
    positions = Counter()
    for config in TASKS_TABLE:
        if config.name not in SHUFFLED_TASKS:
            continue

        for index in range(32):
            row = make_row(index)
            original_row = deepcopy(row)
            doc = config.prompt_function(row, config.name)

            shown = displayed_choices(doc)
            assert sorted(shown) == sorted(row["choices"])
            assert shown[doc.gold_index] == row["choices"][row["target_idx"]]
            assert row == original_row
            positions[doc.gold_index] += 1

    assert len(positions) > 1
    assert positions[0] < sum(positions.values())


def test_reported_subsets_remap_non_first_gold():
    date_understanding = next(config for config in TASKS_TABLE if config.name == "bigbench_hard:date_understanding")
    for target_idx in range(4):
        row = make_row(target_idx, target_idx=target_idx)
        doc = date_understanding.prompt_function(row, date_understanding.name)

        assert displayed_choices(doc)[doc.gold_index] == row["choices"][target_idx]


def test_reported_subsets_prompt_is_deterministic():
    temporal_sequences = next(config for config in TASKS_TABLE if config.name == "bigbench_hard:temporal_sequences")
    row = make_row(7, target_idx=2)

    first = temporal_sequences.prompt_function(dict(row), temporal_sequences.name)
    second = temporal_sequences.prompt_function(dict(row), temporal_sequences.name)

    assert first.query == second.query
    assert first.choices == second.choices
    assert first.gold_index == second.gold_index


def test_other_subsets_keep_existing_prompt_order():
    for config in TASKS_TABLE:
        if config.name in SHUFFLED_TASKS:
            continue

        row = make_row(0, target_idx=2)
        doc = config.prompt_function(row, config.name)

        assert displayed_choices(doc) == row["choices"]
        assert doc.gold_index == row["target_idx"]


def test_only_reported_subset_versions_changed():
    bumped = {config.name: config.version for config in TASKS_TABLE if config.version != 0}

    assert bumped == dict.fromkeys(SHUFFLED_TASKS, 1)


def test_inspect_sample_uses_the_same_order_as_the_prompt():
    for config in TASKS_TABLE:
        for target_idx in (0, 2):
            row = make_row(target_idx, target_idx=target_idx)
            doc = config.prompt_function(dict(row), config.name)
            sample = config.sample_fields(dict(row))

            assert list(sample.choices) == displayed_choices(doc)
            assert sample.target == doc.choices[doc.gold_index]
