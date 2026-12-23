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
from types import SimpleNamespace

import pytest
from huggingface_hub import AsyncInferenceClient

from lighteval.metrics.utils.llm_as_judge import JudgeLM


@pytest.mark.parametrize("fail", [False, True])
def test_inference_judge_closes_client_after_all_requests(monkeypatch, fail):
    started = asyncio.Event()
    events = []

    async def chat_completion(self, *, messages, **kwargs):
        question = messages[0]["content"]
        try:
            if question == "first":
                await started.wait()
                if fail:
                    raise ValueError("judge unavailable")
            else:
                started.set()
                if fail:
                    await asyncio.wait_for(asyncio.Event().wait(), timeout=5)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=question))])
        finally:
            events.append(question)

    async def close(self):
        events.append("close")

    monkeypatch.setattr(AsyncInferenceClient, "chat_completion", chat_completion)
    monkeypatch.setattr(AsyncInferenceClient, "close", close)

    judge = JudgeLM(
        model="test",
        templates=lambda question, **kwargs: [{"role": "user", "content": question}],
        process_judge_response=str.upper,
        judge_backend="inference-providers",
        hf_provider="hf-inference",
    )
    judge.API_MAX_RETRY = 1
    judge.API_RETRY_SLEEP = 0
    batch = (["first", "second"], ["a", "b"], [None, None], [None, None])
    if fail:
        with pytest.raises(Exception, match="Failed to get response from the HF API"):
            judge.evaluate_answer_batch(*batch)
        assert events == ["first", "second", "close"]
    else:
        scores, _, responses = judge.evaluate_answer_batch(*batch)
        assert scores == ["FIRST", "SECOND"]
        assert responses == ["first", "second"]
        assert events == ["second", "first", "close"]
