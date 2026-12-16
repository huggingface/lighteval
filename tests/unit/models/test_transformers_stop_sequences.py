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
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, LogitsProcessor, PreTrainedTokenizerFast

from lighteval.models.model_output import Batch
from lighteval.models.transformers.transformers_model import TransformersModel


@pytest.mark.parametrize("second_stop", ["stop", "end"])
def test_stop_sequences_are_independent_for_each_completion(second_stop):
    vocab = {"[UNK]": 0, "[EOS]": 1, "prompt": 2, "answer": 3, "stop": 4, "end": 5, "[PAD]": 6}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]"
    )

    class ScriptedLogits(LogitsProcessor):
        def __call__(self, input_ids, scores):
            step = input_ids.shape[1] - 1
            assert input_ids.shape[0] == 2
            target = [vocab["stop"], vocab["answer"]] if step == 0 else [vocab["answer"], vocab[second_stop]]
            return torch.full_like(scores, -torch.inf).scatter_(1, torch.tensor(target).unsqueeze(1), 0)

    model = object.__new__(TransformersModel)
    model.model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(vocab),
            n_positions=8,
            n_embd=8,
            n_head=1,
            n_layer=1,
            bos_token_id=None,
            eos_token_id=1,
        )
    ).eval()
    model.accelerator = None
    model._device = torch.device("cpu")
    model._tokenizer = tokenizer
    model.skip_special_tokens = True
    model.generation_config_dict = {
        "temperature": 0.7,
        "do_sample": True,
        "return_dict_in_generate": True,
        "logits_processor": [ScriptedLogits()],
    }
    batch = Batch(
        input_ids=torch.tensor([[vocab["prompt"]]]),
        input_mask=torch.ones((1, 1), dtype=torch.long),
        input_lengths=[1],
        truncated=[0],
        padded=[0],
    )

    responses = model._generate_padded(batch, max_new_tokens=4, stop_tokens=["stop", "end"], num_samples=2)

    assert [text.strip() for text in responses[0].text] == ["", "answer"]
    assert [tokens.tolist() for tokens in responses[0].output_tokens] == [
        [vocab["stop"], vocab["[PAD]"]],
        [vocab["answer"], vocab[second_stop]],
    ]
