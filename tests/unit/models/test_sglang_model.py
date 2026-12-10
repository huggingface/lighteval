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

from lighteval.metrics.metrics_sample import LoglikelihoodAcc
from lighteval.models.sglang.sglang_model import SGLangModel
from lighteval.tasks.requests import Doc


@pytest.mark.parametrize(
    ("short_choices", "short_scores", "short_tokens"),
    [(["1", "3"], [-0.3, -0.2], [[1], [3]]), (["12", "3"], [-0.9, -0.2], [[1, 2], [3]])],
)
def test_loglikelihood_scores_each_documents_own_choices(short_choices, short_scores, short_tokens):
    model = SGLangModel.__new__(SGLangModel)
    model._max_length = 16
    model.prompt_manager = SimpleNamespace(prepare_prompt=lambda doc: doc.query)

    def tokenize_choices(context, choices, pairwise):
        context_id = 10 if context == "Short?" else 20
        return [[context_id] for _ in choices], [[int(token) for token in choice] for choice in choices]

    def generate_choices(input_ids, *, generate):
        assert not generate
        scores = {1: -0.3, 2: -0.6, 3: -0.2, 4: -0.1, 5: -0.3, 6: -0.4}
        outputs = []
        for context_id, *choice_ids in input_ids:
            logprobs = [(scores[token], token, None) for token in choice_ids]
            outputs.append(
                {
                    "text": "Unused generation",
                    "meta_info": {
                        "input_token_logprobs": [(None, context_id, None), *logprobs],
                        "input_top_logprobs": [None, *[[token] for token in logprobs]],
                    },
                }
            )
        return outputs

    model.tok_encode_pair = tokenize_choices
    model._generate = generate_choices
    docs = [
        Doc(query="Short?", choices=short_choices, gold_index=1),
        Doc(query="Longer prompt?", choices=["4", "5", "6"], gold_index=0),
    ]

    short_response, long_response = responses = model.loglikelihood(docs)
    assert short_response.logprobs == pytest.approx(short_scores)
    assert short_response.output_tokens == short_tokens
    assert long_response.logprobs == pytest.approx([-0.1, -0.3, -0.4])
    assert long_response.output_tokens == [[4], [5], [6]]
    assert [LoglikelihoodAcc().compute(doc, response) for doc, response in zip(docs, responses)] == [1, 1]
