# MIT License
#
# Copyright (c) 2024 The HuggingFace Team
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from lighteval.tasks.requests import SamplingMethod
from lighteval.tasks.tasks.hellaswag import hellaswag, hellaswag_harness, hellaswag_harness_prompt
from lighteval.tasks.tasks.piqa import piqa, piqa_harness, piqa_harness_prompt


def test_hellaswag_harness_prompt_scores_endings():
    line = {
        "activity_label": "Removing [title] wallpaper",
        "ctx_a": "A man is in a room",
        "ctx_b": "he starts",
        "endings": ["painting the wall.", "eating a sandwich"],
        "label": "1",
    }

    doc = hellaswag_harness_prompt(line, "hellaswag:harness")

    assert doc.task_name == "hellaswag:harness"
    assert doc.gold_index == 1
    assert "[title]" not in doc.query
    assert doc.query.startswith("Removing. wallpaper:")
    assert "He starts" in doc.query
    assert doc.choices == ["painting the wall.", "eating a sandwich"]


def test_hellaswag_harness_empty_label_is_unlabeled():
    line = {
        "activity_label": "Cycling",
        "ctx_a": "A rider",
        "ctx_b": "pedals",
        "endings": ["uphill", "downhill"],
        "label": "",
    }

    assert hellaswag_harness_prompt(line).gold_index == -1


def test_piqa_harness_prompt_scores_solutions():
    line = {"goal": "Keep a door open", "sol1": "use a stopper", "sol2": "remove the hinges", "label": 0}

    doc = piqa_harness_prompt(line, "piqa:harness")

    assert doc.query == "Question: Keep a door open\nAnswer:"
    assert doc.choices == [" use a stopper", " remove the hinges"]
    assert doc.gold_index == 0


def test_harness_variants_use_loglikelihood_without_changing_defaults():
    assert [metric.metric_name for metric in hellaswag.metrics] == ["em"]
    assert [metric.metric_name for metric in piqa.metrics] == ["em"]
    assert hellaswag.metrics[0].category == SamplingMethod.GENERATIVE
    assert piqa.metrics[0].category == SamplingMethod.GENERATIVE
    assert hellaswag_harness.name == "hellaswag:harness"
    assert piqa_harness.name == "piqa:harness"
    assert [metric.metric_name for metric in hellaswag_harness.metrics] == ["acc"]
    assert [metric.metric_name for metric in piqa_harness.metrics] == ["acc"]
    assert hellaswag_harness.metrics[0].category == SamplingMethod.LOGPROBS
    assert piqa_harness.metrics[0].category == SamplingMethod.LOGPROBS
    assert hellaswag_harness.generation_size == -1
    assert piqa_harness.generation_size == -1
