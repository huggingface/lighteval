# MIT License

# Copyright (c) 2024 The HuggingFace Team

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from functools import partial

import numpy as np

from lighteval.metrics.utils.stderr import _get_callable_name, bootstrap_stderr, get_stderr_function, mean_stderr


class _CallableAggregator:
    def __call__(self, values):
        return max(values)


def test_get_callable_name():
    assert _get_callable_name(max) == "max"
    assert _get_callable_name(partial(max, default=0.0)) == "max"
    assert _get_callable_name(partial(partial(max, default=0.0))) == "max"
    assert _get_callable_name(_CallableAggregator()) == "_CallableAggregator"


def test_get_stderr_function_with_partial_mean():
    assert get_stderr_function(np.mean) is mean_stderr
    assert get_stderr_function(partial(np.mean)) is mean_stderr


def test_bootstrap_stderr_with_partial_aggregation():
    aggregation = partial(max, default=0.0)
    stderr_fn = get_stderr_function(aggregation, number_experiments=20)
    assert stderr_fn is not None

    stderr = stderr_fn([0.0, 1.0])
    assert isinstance(stderr, float)
    assert stderr >= 0.0

    direct_stderr = bootstrap_stderr(aggregation, [0.0, 1.0], number_experiments=20)
    assert isinstance(direct_stderr, float)
    assert direct_stderr >= 0.0


def test_bootstrap_stderr_with_callable_object():
    aggregation = _CallableAggregator()
    stderr_fn = get_stderr_function(aggregation, number_experiments=20)
    assert stderr_fn is not None

    stderr = stderr_fn([0.0, 1.0])
    assert isinstance(stderr, float)
    assert stderr >= 0.0
