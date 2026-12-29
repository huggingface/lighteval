import pytest

from lighteval.tasks.tasks.lcb.codegen_metrics import compute_metrics_from_results


@pytest.mark.parametrize("verdicts", [[], [False], [True, False], [-1], [-2]])
def test_generation_without_passing_tests_gets_no_credit(verdicts):
    metrics = compute_metrics_from_results({7: [verdicts]}, k_list=[1])

    assert metrics["pass@1"] == 0
    assert metrics["detail"]["pass@1"][7] == 0


def test_empty_verdicts_still_count_as_an_attempt():
    metrics = compute_metrics_from_results({7: [[], [True, True], [-1]]}, k_list=[1, 2, 3])

    assert metrics["pass@1"] == pytest.approx(1 / 3)
    assert metrics["pass@2"] == pytest.approx(2 / 3)
    assert metrics["pass@3"] == 1
