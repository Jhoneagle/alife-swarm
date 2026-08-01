"""Order parameters for a continuous field (Lenia).

Total mass is the M2 order parameter: a run is *alive* when mass settles into a
bounded, non-constant band — not zero (died), not saturating (blew up), not flat
(a frozen blob).
"""
import numpy as np


def mass(grid):
    """Sum of all cell values."""
    return float(np.sum(grid))


def center_of_mass(grid):
    """(row, col) centroid; grid center if the field is empty."""
    total = grid.sum()
    if total == 0.0:
        return grid.shape[0] / 2.0, grid.shape[1] / 2.0
    ys = np.arange(grid.shape[0])
    xs = np.arange(grid.shape[1])
    cy = float((grid.sum(axis=1) @ ys) / total)
    cx = float((grid.sum(axis=0) @ xs) / total)
    return cy, cx
