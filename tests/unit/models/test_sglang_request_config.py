from copy import deepcopy
from unittest.mock import Mock

from lighteval.models.sglang.sglang_model import SGLangModel
from lighteval.utils import imports


def test_generation_and_likelihood_use_independent_sampling_parameters(monkeypatch):
    monkeypatch.setattr(imports, "raise_if_package_not_available", Mock())
    model = SGLangModel.__new__(SGLangModel)
    model.sampling_params = {"temperature": 0.6}
    sent_parameters = []

    def generate(*, sampling_params, **kwargs):
        sent_parameters.append(deepcopy(sampling_params))
        return []

    model.model = Mock(generate=generate)

    model._generate([[1]], max_new_tokens=16, stop_tokens=["END"], num_samples=2)
    model._generate([[1, 2]], generate=False)
    assert sent_parameters[1] == {"temperature": 0, "max_new_tokens": 1}

    model._generate([[3]], max_new_tokens=16, stop_tokens=["END"], num_samples=2)
    assert (
        sent_parameters[0]
        == sent_parameters[2]
        == {
            "temperature": 0.6,
            "max_new_tokens": 16,
            "stop": ["END"],
            "n": 2,
        }
    )
    assert model.sampling_params == {"temperature": 0.6}
