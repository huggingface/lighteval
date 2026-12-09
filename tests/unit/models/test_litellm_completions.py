import pytest


@pytest.mark.parametrize("contents", [(None, "Paris"), ("Paris", None), (None, None)])
def test_greedy_until_preserves_each_completion(monkeypatch, tmp_path, contents):
    litellm = pytest.importorskip("litellm")
    from lighteval.models.endpoints.litellm_model import LiteLLMClient, LiteLLMModelConfig
    from lighteval.models.model_input import GenerationParameters
    from lighteval.tasks.requests import Doc

    config = LiteLLMModelConfig(
        model_name="openai/gpt-4o-mini",
        cache_dir=str(tmp_path),
        api_max_retry=1,
        api_retry_sleep=0,
        generation_parameters=GenerationParameters(temperature=0.7),
    )
    model = LiteLLMClient(config)
    model._cache = None
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        return litellm.ModelResponse(
            choices=[
                {"index": index, "message": {"role": "assistant", "content": content, "reasoning_content": str(index)}}
                for index, content in enumerate(contents)
            ]
        )

    monkeypatch.setattr(litellm, "completion", completion)
    doc = Doc(query="What is the capital of France?", choices=["Paris"], gold_index=0, num_samples=2)
    (response,) = model.greedy_until([doc])

    assert response.text == [content or "" for content in contents]
    assert response.reasonings == ["0", "1"]
    assert [call["caching"] for call in calls] == ([True, False] if not any(contents) else [True])
    assert all(call["n"] == 2 for call in calls)
