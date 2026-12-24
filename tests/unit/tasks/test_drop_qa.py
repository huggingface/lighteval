from lighteval.metrics.metrics import Metrics
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.tasks.drop_qa import drop_qa


def test_drop_qa_uses_drop_metric():
    assert drop_qa.metrics == (Metrics.drop.value,)
    none = {"number": "", "date": {"day": "", "month": "", "year": ""}, "spans": []}
    for answer, reply in [
        ({"spans": ["Broncos"]}, " The Broncos"),
        ({"spans": ["Denver Broncos"]}, " Denver Broncos."),
        ({"number": "1000"}, " 1,000"),
    ]:
        line = {
            "passage": "",
            "question": "",
            "answer": {**none, **answer},
            "validated_answers": {"number": [], "date": [], "spans": []},
        }
        doc = drop_qa.prompt_function(line, "drop")
        scores = drop_qa.metrics[0].compute_sample(doc=doc, model_response=ModelResponse(text=[reply]))
        assert scores["em"] == 1.0
        assert scores["f1"] == 1.0
