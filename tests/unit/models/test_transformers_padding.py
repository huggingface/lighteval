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
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import GPT2Config, GPT2LMHeadModel, LogitsProcessor, PreTrainedTokenizerFast

from lighteval.models.model_output import Batch
from lighteval.models.transformers.transformers_model import TransformersModel


@pytest.mark.parametrize("pad_token_id", [0, 4, None])
def test_generation_respects_tokenizer_pad_token_id(pad_token_id):
    vocab = {"zero": 0, "[EOS]": 1, "prompt": 2, "answer": 3, "other": 4}
    backend = Tokenizer(WordLevel(vocab))
    pad_token = backend.id_to_token(pad_token_id) if pad_token_id is not None else None
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token=pad_token, eos_token="[EOS]")

    class ScriptedLogits(LogitsProcessor):
        def __call__(self, input_ids, scores):
            eos = vocab["[EOS]"]
            second_token = vocab["answer"] if input_ids.shape[1] == 1 else eos
            targets = torch.tensor([[eos], [second_token]], device=scores.device)
            return torch.full_like(scores, -torch.inf).scatter_(1, targets, 0)

    model = object.__new__(TransformersModel)
    model.model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(vocab),
            n_positions=8,
            n_embd=8,
            n_head=1,
            n_layer=1,
            bos_token_id=None,
            eos_token_id=vocab["[EOS]"],
        )
    ).eval()
    model.accelerator = None
    model._device = torch.device("cpu")
    model._tokenizer = tokenizer
    model.skip_special_tokens = True
    model.generation_config_dict = {
        "temperature": 0,
        "return_dict_in_generate": True,
        "logits_processor": [ScriptedLogits()],
    }
    batch = Batch(
        input_ids=torch.full((2, 1), vocab["prompt"]),
        input_mask=torch.ones((2, 1), dtype=torch.long),
        input_lengths=[1, 1],
        truncated=[0, 0],
        padded=[0, 0],
    )

    first, second = model._generate_padded(batch, max_new_tokens=2, stop_tokens=[])

    expected_padding = vocab["[EOS]"] if pad_token_id is None else pad_token_id
    assert first.output_tokens[0].tolist() == [vocab["[EOS]"], expected_padding]
    assert second.output_tokens[0].tolist() == [vocab["answer"], vocab["[EOS]"]]
