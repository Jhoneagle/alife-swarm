"""Ray casting — the one bit of real geometry the subsumption vehicle needs.

A distance sensor is a ray from the vehicle that returns how far it can see
before hitting an obstacle or a wall. Kept small and unit-tested on purpose.
All rays take a *unit* direction.
"""
import numpy as np


def ray_wall_distance(origin, direction, width, height, max_dist):
    """Distance from `origin` along `direction` to the [0,width]x[0,height] box."""
    ox, oy = float(origin[0]), float(origin[1])
    dx, dy = float(direction[0]), float(direction[1])
    t = max_dist
    if dx > 1e-12:
        t = min(t, (width - ox) / dx)
    elif dx < -1e-12:
        t = min(t, (0.0 - ox) / dx)
    if dy > 1e-12:
        t = min(t, (height - oy) / dy)
    elif dy < -1e-12:
        t = min(t, (0.0 - oy) / dy)
    return max(0.0, min(t, max_dist))


def ray_circle_distance(origin, direction, centers, radii, max_dist):
    """Nearest forward intersection with any circle, or `max_dist` if none."""
    centers = np.asarray(centers, dtype=float)
    if centers.size == 0:
        return max_dist
    radii = np.asarray(radii, dtype=float)
    direction = np.asarray(direction, dtype=float)
    f = np.asarray(origin, dtype=float) - centers        # (M, 2)
    b = 2.0 * (f @ direction)                            # (M,)
    c = np.einsum("ij,ij->i", f, f) - radii * radii      # (M,)
    disc = b * b - 4.0 * c
    hit = disc >= 0.0
    root = np.sqrt(np.where(hit, disc, 0.0))
    t_near = (-b - root) / 2.0
    t_far = (-b + root) / 2.0
    t = np.where(t_near > 1e-9, t_near, t_far)           # first intersection ahead
    valid = hit & (t > 1e-9)
    t = np.where(valid, t, np.inf)
    return float(min(max_dist, t.min()))


def cast_distance(origin, direction, centers, radii, width, height, max_dist):
    """Clearance ahead: the nearer of the wall hit and the closest circle hit."""
    dw = ray_wall_distance(origin, direction, width, height, max_dist)
    dc = ray_circle_distance(origin, direction, centers, radii, max_dist)
    return min(dw, dc)
