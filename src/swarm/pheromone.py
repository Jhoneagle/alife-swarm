"""The shared environment the swarm coordinates through — two pheromone fields on
a coarse grid. This is the *medium* of stigmergy: ants never talk to each other,
they only read and write these fields.

  home  — laid by searching ants; a gradient centred on the nest that guides
          food-carrying ants back home.
  food  — laid by returning ants; a gradient centred on food that guides
          searching ants out to it.

Each step both fields **evaporate** (multiply toward zero, so stale trails fade —
without this the swarm can never abandon a bad route) and **diffuse** (blend with
their 4-neighbours, so a sharp deposit becomes a followable gradient). Diffusion
is a convolution, the same idea the M2 Lenia kernel used, here as a cheap
4-neighbour blend via `np.roll`.
"""
import numpy as np


class PheromoneField:
    def __init__(self, width, height, cell, evaporation, diffusion, field_max):
        self.cell = float(cell)
        self.gw = max(1, int(width / cell))
        self.gh = max(1, int(height / cell))
        self.evaporation = float(evaporation)
        self.diffusion = float(diffusion)
        self.field_max = float(field_max)
        self.home = np.zeros((self.gh, self.gw))
        self.food = np.zeros((self.gh, self.gw))

    def grid_index(self, pos):
        """World points (N, 2) -> clamped grid (row, col) integer arrays."""
        gx = np.clip((pos[:, 0] / self.cell).astype(int), 0, self.gw - 1)
        gy = np.clip((pos[:, 1] / self.cell).astype(int), 0, self.gh - 1)
        return gy, gx

    def sample(self, field, pos):
        gy, gx = self.grid_index(pos)
        return field[gy, gx]

    def deposit(self, field, pos, amount):
        if pos.shape[0] == 0:
            return
        gy, gx = self.grid_index(pos)
        np.add.at(field, (gy, gx), amount)

    def _evolve(self, f):
        f *= (1.0 - self.evaporation)
        if self.diffusion > 0.0:
            neigh = 0.25 * (np.roll(f, 1, 0) + np.roll(f, -1, 0)
                            + np.roll(f, 1, 1) + np.roll(f, -1, 1))
            f *= (1.0 - self.diffusion)
            f += self.diffusion * neigh
        np.clip(f, 0.0, self.field_max, out=f)

    def step(self):
        self._evolve(self.home)
        self._evolve(self.food)
