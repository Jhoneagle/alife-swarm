import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402

from core.vector import limit_magnitude, normalize  # noqa: E402


def test_limit_caps_magnitude():
    v = np.array([[3.0, 4.0]])  # magnitude 5
    out = limit_magnitude(v, 2.0)
    assert np.isclose(np.linalg.norm(out), 2.0)


def test_limit_leaves_small_untouched():
    v = np.array([[0.3, 0.4]])  # magnitude 0.5
    out = limit_magnitude(v, 2.0)
    assert np.allclose(out, v)


def test_normalize_zero_is_safe():
    v = np.array([[0.0, 0.0]])
    assert np.allclose(normalize(v), 0.0)


def test_normalize_unit_length():
    v = np.array([[3.0, 4.0]])
    assert np.isclose(np.linalg.norm(normalize(v)), 1.0)
