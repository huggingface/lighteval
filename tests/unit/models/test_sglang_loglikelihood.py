from unittest.mock import Mock

from lighteval.models.sglang.sglang_model import SGLangModel
from lighteval.tasks.requests import Doc


def test_loglikelihood_keeps_each_documents_choice_scores():
    model = SGLangModel.__new__(SGLangModel)
    model._max_length = 64
    model.prompt_manager = Mock(prepare_prompt=lambda doc: doc.query)
    model.tok_encode_pair = Mock(
        side_effect=lambda query, choices, **_: (
            [[len(query)] for _ in choices],
            [[int(choice)] for choice in choices],
        )
    )

    def generate(inputs, generate):
        assert not generate
        return [
            {
                "text": "",
                "meta_info": {
                    "input_token_logprobs": [None, (-choice / 10, choice, None)],
                    "input_top_logprobs": [None, [(-choice / 10, choice, None)]],
                },
            }
            for _, choice in inputs
        ]

    model._generate = Mock(side_effect=generate)
    docs = [
        Doc(query="short", choices=["1", "2"], gold_index=0),
        Doc(query="longer prompt", choices=["3", "4", "5"], gold_index=0),
    ]

    responses = model._loglikelihood_tokens(docs)

    assert [r.logprobs for r in responses] == [[[-0.1], [-0.2]], [[-0.3], [-0.4], [-0.5]]]
    assert [r.argmax_logits_eq_gold for r in responses] == [[True, True], [True, True, True]]
