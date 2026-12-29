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

from lighteval.logging.info_loggers import DetailsLogger
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.requests import Doc


def test_details_logger_aggregate_empty_is_noop():
    logger = DetailsLogger()
    logger.aggregate()

    assert len(logger.compiled_details) == 0
    assert logger.compiled_details_over_all_tasks.hashes == {}


def test_details_logger_aggregate_non_empty_computes_hashes():
    logger = DetailsLogger()
    doc = Doc(task_name="test|0", query="What is 2+2?", choices=["4"], gold_index=0)
    resp = ModelResponse(text=["4"], input_tokens=[1, 2], output_tokens=[3])
    logger.log("test|0", doc, resp, {"acc": 1.0})

    logger.aggregate()

    assert "test|0" in logger.compiled_details
    assert set(logger.compiled_details_over_all_tasks.hashes.keys()) == {
        "hash_examples",
        "hash_full_prompts",
        "hash_input_tokens",
        "hash_cont_tokens",
    }
