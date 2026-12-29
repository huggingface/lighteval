# MIT License

# Copyright (c) 2026 The HuggingFace Team

import pytest

from lighteval.tasks.multilingual.tasks.swiss_legal.main import LEXamMCQTask


@pytest.mark.parametrize("with_idk", [False, True])
def test_lexam_mcq_choice_order_is_independent_of_previous_prompts(with_idk):
    row = {
        "id": "question-1",
        "course": "Law",
        "question": "Which statement is correct?",
        "choices": "['alpha', 'beta', 'gamma', 'delta']",
        "gold": 1,
    }
    prompt = LEXamMCQTask("en", 4, with_idk).prompt_function
    first = prompt(row)
    prompt({**row, "id": "question-2", "question": "Which statement is incorrect?"})
    repeated = prompt(row)

    assert repeated.query == first.query
    assert repeated.get_golds() == first.get_golds()
    assert f"{first.get_golds()[0]}) beta" in first.query.splitlines()


def test_lexam_mcq_idk_preserves_the_original_choice_labels():
    choices = [f"Option {i}" for i in range(8)]
    row = {"course": "Law", "question": "Pick one.", "choices": choices.copy(), "gold": 3}
    plain = LEXamMCQTask("en", 8, with_idk=False).prompt_function(row)
    calibrated = LEXamMCQTask("en", 8, with_idk=True).prompt_function(row)

    assert row["choices"] == choices
    assert calibrated.choices == [*plain.choices, "I"]
    assert "I) I don't know" in calibrated.query.splitlines()
    assert calibrated.get_golds() == plain.get_golds()
    for line in plain.query.splitlines():
        if ") Option " in line:
            assert line in calibrated.query.splitlines()
