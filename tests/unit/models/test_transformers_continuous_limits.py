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

from types import SimpleNamespace

import pytest
from transformers import GenerationConfig

from lighteval.models.model_input import GenerationParameters
from lighteval.models.transformers.transformers_model import TransformersModel
from lighteval.tasks.requests import Doc


@pytest.mark.parametrize("override", [None, 29])
def test_continuous_batching_respects_generation_limits(override):
    model = object.__new__(TransformersModel)
    model.continuous_batching = True
    model.use_chat_template = True
    model.config = SimpleNamespace(generation_parameters=GenerationParameters(max_new_tokens=override))
    model._add_special_tokens = False
    model._max_length = 64
    model.skip_special_tokens = True
    model.prompt_manager = SimpleNamespace(prepare_prompt=lambda doc: doc.query)
    limits = {}

    class Tokenizer:
        def __call__(self, contexts, **kwargs):
            return {"input_ids": [[int(context)] for context in contexts]}

        @staticmethod
        def decode(ids, **kwargs):
            return str(ids[0])

    def generate_batch(*, inputs, generation_config):
        for tokens in inputs:
            limits[tokens[0]] = generation_config.max_new_tokens
        return {
            str(index): SimpleNamespace(prompt_ids=tokens, generated_tokens=tokens)
            for index, tokens in enumerate(inputs)
        }

    model._tokenizer = Tokenizer()
    model.model = SimpleNamespace(generation_config=GenerationConfig(max_new_tokens=10), generate_batch=generate_batch)
    docs = [
        Doc(query="2", choices=["2"], gold_index=0, generation_size=7),
        Doc(query="1", choices=["1"], gold_index=0, generation_size=13),
        Doc(query="3", choices=["3"], gold_index=0),
    ]

    responses = model.greedy_until(docs)

    assert [response.text for response in responses] == [["2"], ["1"], ["3"]]
    assert limits == ({1: 13, 2: 7, 3: 10} if override is None else {1: 29, 2: 29, 3: 29})
    assert model.model.generation_config.max_new_tokens == 10
