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

import asyncio

import pytest

from lighteval.models.model_output import ModelResponse
from lighteval.pipeline import Pipeline
from lighteval.tasks.requests import Doc, SamplingMethod


def _make_doc(task_name: str = "wikitext|0") -> Doc:
    return Doc(task_name=task_name, query="Hello world", choices=[""], gold_index=0)


def test_run_model_calls_cleanup_on_sync_exception():
    class FailingSyncModel:
        is_async = False

        def __init__(self):
            self.cleanup_called = False

        def greedy_until(self, docs):
            raise RuntimeError("inference failure")

        def cleanup(self):
            self.cleanup_called = True

    pipe = Pipeline.__new__(Pipeline)
    pipe.model = FailingSyncModel()
    pipe.sampling_docs = {SamplingMethod.GENERATIVE: [_make_doc("gsm8k|0")]}

    with pytest.raises(RuntimeError, match="inference failure"):
        pipe._run_model()

    assert pipe.model.cleanup_called is True


def test_run_model_calls_cleanup_on_async_exception_and_cancel():
    class FailingAsyncModel:
        is_async = True

        def __init__(self, exc):
            self.exc = exc
            self.cleanup_called = False

        async def greedy_until(self, docs):
            raise self.exc

        def cleanup(self):
            self.cleanup_called = True

    for exc in (RuntimeError("async failure"), asyncio.CancelledError()):
        pipe = Pipeline.__new__(Pipeline)
        pipe.model = FailingAsyncModel(exc)
        pipe.sampling_docs = {SamplingMethod.GENERATIVE: [_make_doc("gsm8k|0")]}

        with pytest.raises(type(exc)):
            pipe._run_model()

        assert pipe.model.cleanup_called is True


def test_run_model_async_dispatches_perplexity_coroutine():
    class AsyncPerplexityModel:
        is_async = True

        def __init__(self):
            self.called_with = None
            self.cleanup_called = False

        async def loglikelihood_rolling(self, docs):
            self.called_with = docs
            return [ModelResponse(logprobs=[-1.25]) for _ in docs]

        def cleanup(self):
            self.cleanup_called = True

    docs = [_make_doc()]
    pipe = Pipeline.__new__(Pipeline)
    pipe.model = AsyncPerplexityModel()
    pipe.sampling_docs = {SamplingMethod.PERPLEXITY: docs}

    outputs = pipe._run_model()

    assert pipe.model.called_with == docs
    assert SamplingMethod.PERPLEXITY in outputs
    assert len(outputs[SamplingMethod.PERPLEXITY]) == 1
    assert outputs[SamplingMethod.PERPLEXITY][0].logprobs == [-1.25]
    assert pipe.model.cleanup_called is True


def test_run_model_async_perplexity_surfaces_sync_not_implemented_and_cleans_up():
    class SyncNotImplementedAsyncModel:
        is_async = True

        def __init__(self):
            self.cleanup_called = False

        def loglikelihood_rolling(self, docs):
            raise NotImplementedError()

        def cleanup(self):
            self.cleanup_called = True

    pipe = Pipeline.__new__(Pipeline)
    pipe.model = SyncNotImplementedAsyncModel()
    pipe.sampling_docs = {SamplingMethod.PERPLEXITY: [_make_doc()]}

    with pytest.raises(NotImplementedError):
        pipe._run_model()

    assert pipe.model.cleanup_called is True


def test_run_model_async_dispatches_sync_perplexity_return_value():
    class SyncPerplexityAsyncModel:
        is_async = True

        def __init__(self):
            self.cleanup_called = False

        def loglikelihood_rolling(self, docs):
            return [ModelResponse(logprobs=[-2.5]) for _ in docs]

        def cleanup(self):
            self.cleanup_called = True

    docs = [_make_doc()]
    pipe = Pipeline.__new__(Pipeline)
    pipe.model = SyncPerplexityAsyncModel()
    pipe.sampling_docs = {SamplingMethod.PERPLEXITY: docs}

    outputs = pipe._run_model()

    assert SamplingMethod.PERPLEXITY in outputs
    assert outputs[SamplingMethod.PERPLEXITY][0].logprobs == [-2.5]
    assert pipe.model.cleanup_called is True
