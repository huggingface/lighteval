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
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from typer.testing import CliRunner

from lighteval.main_tasks import app
from lighteval.tasks.lighteval_task import LightevalTask, LightevalTaskConfig
from lighteval.tasks.registry import Registry
from lighteval.tasks.requests import Doc


@pytest.fixture
def inspect_task(monkeypatch):
    def prompt(item, task_name):
        return Doc(query=item["text"], choices=["gold"], gold_index=0, task_name=task_name)

    config = LightevalTaskConfig(
        name="demo",
        prompt_function=prompt,
        hf_repo="local",
        hf_subset="default",
        metrics=[],
        evaluation_splits=["test"],
        few_shots_split="train",
        few_shots_select="sequential",
    )
    dataset = {"train": [{"text": "first"}, {"text": "second"}], "test": [{"text": "final question"}]}
    monkeypatch.setattr(Registry, "load_all_task_configs", lambda **kwargs: {"demo": config})
    monkeypatch.setattr(LightevalTask, "download_dataset_worker", staticmethod(lambda task: dataset))

    def run(*args):
        result = CliRunner().invoke(app, ["inspect", "demo|2", *args])
        assert result.exit_code == 0, result.output or result.exception
        return result.output

    return run


def test_inspect_raw_by_default(inspect_task):
    output = inspect_task()
    assert "final question" in output
    assert "first" not in output


def test_inspect_fewshot_prompt(inspect_task):
    assert "first gold\n\nsecond gold\n\nfinal question" in inspect_task("--show-prompt")


def test_inspect_no_samples(inspect_task):
    assert "final question" not in inspect_task("--show-prompt", "--num-samples", "0")


def test_inspect_prompt_budget(inspect_task, tmp_path):
    tokenizer = Tokenizer(models.WordLevel({"first": 0, "second": 1, "gold": 2, "final": 3, "question": 4}))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer).save_pretrained(tmp_path)
    args = ["--show-prompt", "--tokenizer", str(tmp_path), "--max-length"]
    full = inspect_task(*args, "6")
    assert "6 tokens" in full
    assert "first gold\n\nsecond gold\n\nfinal question" in full
    output = inspect_task(*args, "4")
    assert "second gold final question" in output
    assert "first" not in output
    assert "4 of 6 tokens" in output


def test_inspect_prompt_requires_tokenizer_for_truncation():
    result = CliRunner().invoke(app, ["inspect", "demo|2", "--show-prompt", "--max-length", "4"])
    assert result.exit_code == 2
    assert "--tokenizer" in result.output


def test_inspect_chat_prompt(inspect_task, tmp_path):
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    chat = PreTrainedTokenizerFast(tokenizer_object=tokenizer)
    chat.chat_template = (
        "{% for message in messages %}{{ message.role }}:{{ message.content }};{% endfor %}"
        "{% if add_generation_prompt %}assistant:{% endif %}"
    )
    chat.save_pretrained(tmp_path)
    output = inspect_task("--show-prompt", "--tokenizer", str(tmp_path))
    assert "user:first;assistant:gold;user:second;assistant:gold;user:final question;assistant:" in output
