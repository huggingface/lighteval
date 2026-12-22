from unittest.mock import Mock

import pytest

from lighteval.models.sglang.sglang_model import SGLangModel
from lighteval.tasks.requests import Doc


@pytest.mark.parametrize("num_samples", [1, 2])
def test_generations_belong_to_the_input_prompt(monkeypatch, num_samples):
    model = SGLangModel.__new__(SGLangModel)
    model._max_length = 64
    model._add_special_tokens = False
    model.use_chat_template = False
    model.prompt_manager = Mock(prepare_prompt=lambda doc: doc.query)
    model._tokenizer = Mock(side_effect=lambda prompts, **_: {"input_ids": [[len(prompt)] for prompt in prompts]})

    def generate(inputs, num_samples, **_):
        return [
            {
                "text": f"{prompt[0]}:{sample}",
                "meta_info": {"output_token_logprobs": [(-0.5 * (sample + 1), prompt[0] * 10 + sample, None)]},
            }
            for prompt in inputs
            for sample in range(num_samples)
        ]

    mocked_generate = Mock(side_effect=generate)
    monkeypatch.setattr(model, "_generate", mocked_generate)
    docs = [
        Doc(query="short", choices=[""], gold_index=0, num_samples=num_samples, generation_size=8),
        Doc(query="longer prompt", choices=[""], gold_index=0, num_samples=num_samples, generation_size=8),
    ]

    responses = model._greedy_until(docs)

    assert mocked_generate.call_count == 1
    assert len(responses) == len(docs)
    for doc, response in zip(docs, responses):
        length = len(doc.query)
        assert response.input_tokens == [length]
        assert response.text == [f"{length}:{sample}" for sample in range(num_samples)]
        assert response.output_tokens == [[length * 10 + sample] for sample in range(num_samples)]
        assert response.logprobs == [[-0.5 * (sample + 1)] for sample in range(num_samples)]
