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

from datasets import Dataset, DatasetDict

from lighteval.tasks.lighteval_task import LightevalTask
from lighteval.tasks.tasks.piqa import piqa


def test_piqa_excludes_unlabeled_test_examples():
    task = LightevalTask(piqa)
    choices = {"sol1": "Use a towel.", "sol2": "Use a hammer."}
    task.dataset = DatasetDict(
        validation=Dataset.from_list(
            [
                {**choices, "goal": "Dry a dish.", "label": 0},
                {**choices, "goal": "Drive a nail.", "label": 1},
            ]
        ),
        test=Dataset.from_list([{**choices, "goal": "Dry a glass.", "label": -1}]),
    )

    assert [doc.get_golds() for doc in task.eval_docs()] == [["A"], ["B"]]
    assert task.fewshot_split == "train"
