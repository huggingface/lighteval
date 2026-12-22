from unittest.mock import Mock

import pytest

from lighteval.models.sglang import sglang_model
from lighteval.models.sglang.sglang_model import SGLangModel, SGLangModelConfig


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_sglang_engine_receives_the_configured_device(monkeypatch, tmp_path, device):
    engine = Mock()
    monkeypatch.setattr(sglang_model, "Engine", engine)
    monkeypatch.setattr(SGLangModel, "_create_auto_tokenizer", Mock())
    config = SGLangModelConfig(
        model_name="test/model",
        device=device,
        cache_dir=str(tmp_path),
        override_chat_template=False,
    )

    SGLangModel(config)

    assert engine.call_args.kwargs["device"] == device
