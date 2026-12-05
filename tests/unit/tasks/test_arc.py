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

import pytest

from lighteval.tasks.tasks.arc import arc_prompt, record_to_sample


def make_record(labels, answer_key):
    return {
        "question": "Which gas do plants take in?",
        "choices": {"text": ["oxygen", "carbon dioxide", "nitrogen", "helium"][: len(labels)], "label": labels},
        "answerKey": answer_key,
    }


@pytest.mark.parametrize(
    "labels,answer_key,expected",
    [
        (["A", "B", "C", "D"], "B", "B"),
        # About 2% of ARC-Challenge and 4% of ARC-Easy test questions use numeric labels.
        (["1", "2", "3", "4"], "2", "B"),
        (["1", "2", "3"], "3", "C"),
    ],
)
def test_record_to_sample_target_is_a_letter(labels, answer_key, expected):
    record = make_record(labels, answer_key)
    sample = record_to_sample(record)

    assert sample.target == expected
    # The inspect target points at the same choice as the Doc's gold index.
    assert "ABCDE".index(sample.target) == arc_prompt(record).gold_index
