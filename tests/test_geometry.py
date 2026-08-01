import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402

from core.geometry import (            # noqa: E402
    cast_distance,
    ray_circle_distance,
    ray_wall_distance,
)


def test_ray_hits_circle_at_known_distance():
    # Origin at 0, aiming +x, circle centered at x=10 with radius 2 -> hit at 8.
    d = ray_circle_distance([0.0, 0.0], [1.0, 0.0], [[10.0, 0.0]], [2.0], 100.0)
    assert np.isclose(d, 8.0)


def test_ray_misses_circle_returns_max():
    # Aiming +y past a circle on the +x axis -> no hit -> clamps to max_dist.
    d = ray_circle_distance([0.0, 0.0], [0.0, 1.0], [[10.0, 0.0]], [2.0], 50.0)
    assert d == 50.0


def test_no_circles_returns_max():
    d = ray_circle_distance([0.0, 0.0], [1.0, 0.0], np.zeros((0, 2)), np.zeros(0), 42.0)
    assert d == 42.0


def test_wall_distance():
    d = ray_wall_distance([5.0, 5.0], [1.0, 0.0], 10.0, 10.0, 100.0)
    assert np.isclose(d, 5.0)


def test_cast_takes_nearer_of_wall_and_circle():
    # Circle at x=3 (hit at 2) sits before the wall at x=100 -> circle wins.
    d = cast_distance([0.0, 5.0], [1.0, 0.0], [[3.0, 5.0]], [1.0], 100.0, 100.0, 100.0)
    assert np.isclose(d, 2.0)
