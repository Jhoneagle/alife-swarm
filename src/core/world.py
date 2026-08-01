"""The environment the vehicle senses — the world half of 'intelligence without
representation'. Competence comes from coupling to these fields, not from an
internal map the agent stores.
"""
import numpy as np


def light_intensity(pos, light_pos, scale):
    """Radial light field in [0, 1]: 1 at the source, fading with distance.

    Accepts a single point (shape (2,)) -> scalar, or many points (N, 2) -> (N,).
    """
    diff = np.asarray(pos, dtype=float) - np.asarray(light_pos, dtype=float)
    d2 = np.sum(diff * diff, axis=-1)
    return 1.0 / (1.0 + d2 / (scale * scale))
