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

from lighteval.models.dummy.dummy_model import DummyModel, DummyModelConfig
from lighteval.tasks.requests import Doc


def test_loglikelihood_rolling_accepts_perplexity_docs_without_choices():
    model = DummyModel(config=DummyModelConfig(seed=42))
    model._cache = None
    doc = Doc(query="The quick brown fox jumps over the lazy dog", choices=None, gold_index=0)

    responses = model.loglikelihood_rolling([doc])

    assert len(responses) == 1
    assert len(responses[0].logprobs) == 1
    assert doc.choices is None
    assert doc.query == "The quick brown fox jumps over the lazy dog"


def test_loglikelihood_rolling_keeps_one_score_per_choice_when_present():
    model = DummyModel(config=DummyModelConfig(seed=42))
    model._cache = None
    doc = Doc(query="unused", choices=["alpha", "beta"], gold_index=0)

    responses = model.loglikelihood_rolling([doc])

    assert len(responses[0].logprobs) == 2
    assert len(responses[0].argmax_logits_eq_gold) == 2
