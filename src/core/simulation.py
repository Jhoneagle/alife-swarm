"""Boids flocking — Reynolds' three rules, fully vectorized in NumPy.

Neighbor search here is O(N^2) all-pairs: correct and fine to ~1000 agents.
For the M0 stretch goal, swap in core.spatial_grid to scale further.
"""
import numpy as np

from core.config import BoidsConfig
from core.vector import limit_magnitude, normalize


class BoidsSimulation:
    def __init__(self, config: BoidsConfig):
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)
        self.pos = self.rng.uniform(
            [0.0, 0.0], [config.width, config.height], size=(config.n, 2)
        )
        angle = self.rng.uniform(0.0, 2.0 * np.pi, size=config.n)
        self.vel = np.stack([np.cos(angle), np.sin(angle)], axis=1) * config.max_speed

    def _steer(self, desired_dir, active):
        """Reynolds steering: turn toward a desired direction, force-limited."""
        desired = normalize(desired_dir) * self.cfg.max_speed
        steer = limit_magnitude(desired - self.vel, self.cfg.max_force)
        steer[~active] = 0.0
        return steer

    def step(self):
        cfg = self.cfg
        P, V = self.pos, self.vel

        # D[i, j] = P[j] - P[i]; squared distances with self-pairs masked out.
        D = P[None, :, :] - P[:, None, :]
        dist2 = np.einsum("ijk,ijk->ij", D, D)
        np.fill_diagonal(dist2, np.inf)

        perc = dist2 < cfg.perception_radius ** 2
        sep = dist2 < cfg.separation_radius ** 2

        perc_count = perc.sum(axis=1)
        perc_active = perc_count > 0
        safe_count = np.where(perc_count > 0, perc_count, 1)[:, None]

        # Alignment: match the average heading of perceived neighbors.
        avg_vel = (perc @ V) / safe_count
        align = self._steer(avg_vel, perc_active)

        # Cohesion: steer toward the neighbor centroid.
        centroid = (perc @ P) / safe_count
        cohere = self._steer(centroid - P, perc_active)

        # Separation: steer away, weighted by inverse distance.
        dist = np.sqrt(dist2)
        weight = np.divide(sep, dist, out=np.zeros_like(dist), where=sep)
        away = -D  # P[i] - P[j]
        sep_sum = np.einsum("ij,ijk->ik", weight, away)
        sep_active = sep.sum(axis=1) > 0
        separate = self._steer(sep_sum, sep_active)

        acc = (
            cfg.weight_alignment * align
            + cfg.weight_cohesion * cohere
            + cfg.weight_separation * separate
        )

        # Integrate: update all velocities first, then positions (wrap-around).
        self.vel = limit_magnitude(V + acc * cfg.dt, cfg.max_speed)
        self.pos = (P + self.vel * cfg.dt) % [cfg.width, cfg.height]
