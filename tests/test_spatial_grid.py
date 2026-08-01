import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402

from core.spatial_grid import SpatialGrid  # noqa: E402


def test_neighbors_include_close_exclude_far():
    pos = np.array([[10.0, 10.0], [12.0, 12.0], [500.0, 500.0]])
    grid = SpatialGrid(1000, 1000, 50).build(pos)
    nb = grid.neighbors(0, pos)
    assert 1 in nb
    assert 2 not in nb


def test_excludes_self():
    pos = np.array([[10.0, 10.0], [12.0, 12.0]])
    grid = SpatialGrid(1000, 1000, 50).build(pos)
    assert 0 not in grid.neighbors(0, pos)
