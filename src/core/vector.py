"""Vectorized 2D helpers used across the simulation."""
import numpy as np


def limit_magnitude(vec, max_mag):
    """Scale rows of `vec` so no row exceeds `max_mag` in length."""
    mag = np.linalg.norm(vec, axis=-1, keepdims=True)
    scale = np.minimum(1.0, max_mag / np.where(mag > 0, mag, 1.0))
    return vec * scale


def normalize(vec):
    """Unit-length rows; zero rows stay zero (no divide-by-zero)."""
    mag = np.linalg.norm(vec, axis=-1, keepdims=True)
    return np.divide(vec, mag, out=np.zeros_like(vec), where=mag > 0)
