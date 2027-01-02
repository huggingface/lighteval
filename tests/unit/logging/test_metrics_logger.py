# MIT License

# Copyright (c) 2024 The HuggingFace Team

from lighteval.logging.info_loggers import MetricsLogger


class CustomTask:
    def __init__(self, metrics):
        self.metrics = metrics

    def aggregation(self):
        return {name: lambda values: sum(values) / len(values) for name in self.metrics}


def _aggregate(rows, order, bootstrap_iters):
    logger = MetricsLogger()
    task_dict = {
        key: CustomTask(set().union(*(row.keys() for row in records)))
        for key, records in rows.items()
    }
    for key in order:
        for record in rows[key]:
            logger.log(key, record)
    logger.aggregate(task_dict, bootstrap_iters=bootstrap_iters)
    return logger.metric_aggregated


def test_group_average_does_not_invent_missing_metrics():
    first = "bigbench:arithmetic_bb|0"
    second = "bigbench:abstract_narrative_understanding|0"
    rows = {
        first: [{"acc": 1.0, "em": 1.0}, {"acc": 1.0, "em": 0.0}],
        second: [{"acc": 0.0}, {"acc": 1.0}],
    }

    forward = _aggregate(rows, (first, second), bootstrap_iters=0)
    reverse = _aggregate(rows, (second, first), bootstrap_iters=0)

    assert "em" not in forward[second]
    assert "em" not in reverse[second]
    assert forward["bigbench:_average|0"]["acc"] == reverse["bigbench:_average|0"]["acc"]
    assert forward["bigbench:_average|0"]["em"] == reverse["bigbench:_average|0"]["em"]
    assert forward["bigbench:_average|0"]["em"] == 0.5


def test_group_average_omits_stderr_when_a_subtask_has_none():
    first = "toy:a|0"
    second = "toy:b|0"
    rows = {first: [{"em": 1.0}, {"em": 0.0}], second: [{"em": 1.0}]}

    forward = _aggregate(rows, (first, second), bootstrap_iters=20)
    reverse = _aggregate(rows, (second, first), bootstrap_iters=20)

    assert "em_stderr" not in forward[second]
    assert "em_stderr" not in reverse[second]
    assert "em_stderr" not in forward["toy:_average|0"]
    assert "em_stderr" not in reverse["toy:_average|0"]
    assert forward["toy:_average|0"]["em"] == reverse["toy:_average|0"]["em"]
