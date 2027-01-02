# MIT License

from inspect_ai.dataset import MemoryDataset

from lighteval.tasks.tasks.gsm_plus import gsm_plus


def test_gsm_plus_inspect_evaluates_same_questions_as_native():
    records = [
        {
            "question": "How many apples remain after eating two?",
            "solution": "The initial quantity is missing. #### None",
            "answer": "None",
            "perturbation_type": "critical thinking",
        },
        {
            "question": "How many apples remain after eating two of two?",
            "solution": "2 - 2 = 0 #### 0",
            "answer": "0",
            "perturbation_type": "numerical substitution",
        },
    ]
    docs = [doc for row in records if (doc := gsm_plus.prompt_function(row, gsm_plus.name)) is not None]
    samples = MemoryDataset([gsm_plus.sample_fields(row) for row in records])
    if gsm_plus.filter is not None:
        samples = samples.filter(gsm_plus.filter)

    assert [sample.target for sample in samples] == [doc.get_golds()[0] for doc in docs] == ["0"]
    assert samples[0].input == records[1]["question"]
    assert samples[0].metadata["reasoning"] == records[1]["solution"]
