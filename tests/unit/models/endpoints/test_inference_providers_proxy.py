from importlib.metadata import version
from unittest.mock import Mock

import pytest
from huggingface_hub import AsyncInferenceClient
from packaging.version import Version

from lighteval.models.endpoints.inference_providers_model import AutoTokenizer, InferenceProvidersModelConfig
from lighteval.models.model_loader import load_model


@pytest.fixture
def model_config(tmp_path, monkeypatch):
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", Mock())
    return {
        "model_name": "example/test-model",
        "provider": "hf-inference",
        "timeout": 10,
        "org_to_bill": "test-organization",
        "cache_dir": str(tmp_path),
    }


@pytest.mark.parametrize("proxy_config", [{}, {"proxies": None}])
def test_load_inference_providers_with_default_proxy_config(model_config, proxy_config):
    model = load_model(InferenceProvidersModelConfig(**model_config, **proxy_config))

    assert isinstance(model.client, AsyncInferenceClient)
    assert model.client.provider == "hf-inference"
    assert model.client.timeout == 10
    assert model.client.headers["X-HF-Bill-To"] == "test-organization"


def test_load_inference_providers_with_explicit_proxy_config(model_config):
    proxies = "http://proxy.example:8080"
    config = InferenceProvidersModelConfig(**model_config, proxies=proxies)

    if Version(version("huggingface_hub")).major >= 1:
        with pytest.raises(ValueError, match="HTTP_PROXY and HTTPS_PROXY"):
            load_model(config)
    else:
        assert load_model(config).client.proxies == proxies
