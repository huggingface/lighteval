"""Unit tests for the MT-Bench judge response parser.

The judge prompt asks for the score inside ``<score></score>`` tags, so the
parser has to accept the tags with no surrounding whitespace and scores with
more than one digit.
"""

import pytest

from lighteval.tasks.tasks.mt_bench.main import process_judge_response


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("<score> 5 </score>", 5),
        ("<score>5</score>", 5),
        ("<score> 10 </score>", 10),
        ("<score>10</score>", 10),
        ("<score>\n7\n</score>", 7),
        ("I would rate this answer <score> 8 </score> overall.", 8),
    ],
)
def test_process_judge_response_parses_score(response, expected):
    assert process_judge_response(response) == expected


@pytest.mark.parametrize(
    "response",
    [
        "no score tags here",
        "<score></score>",
        "<score> </score>",
        "<score>great</score>",
    ],
)
def test_process_judge_response_returns_zero_without_a_score(response):
    assert process_judge_response(response) == 0
