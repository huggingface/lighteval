import pytest

from lighteval.metrics.utils.judge_utils import process_judge_response_simpleqa
from lighteval.tasks.multilingual.tasks.arabic import process_judge_response as process_alrage_judge_response


@pytest.mark.parametrize(
    "response, expected",
    [
        ("A", 1.0),
        ("A.", 1.0),
        ("A\n", 1.0),
        (" A ", 1.0),
        ("**A**", 1.0),
        ("A: CORRECT", 1.0),
        ("CORRECT", 1.0),
        ("B", 0.0),
        ("B: INCORRECT", 0.0),
        ("INCORRECT", 0.0),
        ("C", 0.0),
        ("NOT_ATTEMPTED", 0.0),
    ],
)
def test_simpleqa_reads_the_grade_the_judge_leads_with(response, expected):
    assert process_judge_response_simpleqa(response) == expected


@pytest.mark.parametrize("response", ["", "Answer: A", "The grade is A", "Apple", "a"])
def test_simpleqa_reply_without_a_leading_grade_scores_zero_and_warns(response, caplog):
    assert process_judge_response_simpleqa(response) == 0.0
    assert "Unknown response from judge" in caplog.text


@pytest.mark.parametrize(
    "response, expected",
    [
        ("8", 0.8),
        (" 10 ", 1.0),
        ("8.5", 0.85),
        ("8.", 0.8),
        ("**8**", 0.8),
        ("8/10", 0.8),
        ("7 من 10", 0.7),
        ("التقييم: 7", 0.7),
        ("٨", 0.8),
        ("٨/١٠", 0.8),
        ("12", 1.0),
    ],
)
def test_alrage_judge_reads_the_score(response, expected):
    assert process_alrage_judge_response(response) == pytest.approx(expected)


@pytest.mark.parametrize("response", ["", "لا أعرف", "From 0 to 10 I give 7"])
def test_alrage_judge_reply_without_a_score_scores_zero_and_warns(response, caplog):
    assert process_alrage_judge_response(response) == 0.0
    assert "No 0-10 score found" in caplog.text
