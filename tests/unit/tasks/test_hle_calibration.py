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

import numpy as np

from lighteval.tasks.tasks.hle import calib_err


def _always_confident(n, accuracy):
    # Confidence is on the 0-1 scale that calib_err expects: (almost) always 1.0, with a tiny
    # strictly increasing offset so the sort order is deterministic. One in every
    # 1/accuracy examples is correct, so every bin has the same accuracy.
    confidence = np.linspace(1 - 1e-9, 1, n)
    correct = np.arange(n) % round(1 / accuracy) == 0
    return confidence, correct


def test_calib_err_single_bin_is_not_zero():
    # 150 examples form a single bin of size 150. The model is always 100% confident
    # but only 10% accurate, so the calibration error must be 0.9, not 0.
    confidence, correct = _always_confident(150, 0.1)
    assert np.isclose(calib_err(confidence, correct, p="2", beta=100), 0.9)


def test_calib_err_includes_last_bin():
    # 250 examples form two bins (100 and 150). The last bin must be counted.
    confidence, correct = _always_confident(250, 0.1)
    assert np.isclose(calib_err(confidence, correct, p="2", beta=100), 0.9)


def test_calib_err_does_not_depend_on_bin_count():
    # Same confidence/accuracy profile at different sizes should give the same value.
    values = [calib_err(*_always_confident(n, 0.1), p="2", beta=100) for n in (150, 250, 1000)]
    assert np.allclose(values, values[0])
