"""Order parameters — quantify *when* emergence happens, not just eyeball it."""
import numpy as np


def alignment_order(vel):
    """Mean normalized velocity: 0 = disordered, 1 = a perfectly aligned flock."""
    speeds = np.linalg.norm(vel, axis=1)
    total = speeds.sum()
    if total == 0:
        return 0.0
    return float(np.linalg.norm(vel.sum(axis=0)) / total)
