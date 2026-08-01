"""Uniform spatial grid for near-O(N) neighbor queries.

Optional accelerator for the O(N^2) all-pairs step in BoidsSimulation.
Wire it in for the M0 stretch goal (scaling past ~1000 agents).
"""
import numpy as np


class SpatialGrid:
    def __init__(self, width, height, cell_size):
        self.width = width
        self.height = height
        self.cell = cell_size
        self.cols = max(1, int(np.ceil(width / cell_size)))
        self.rows = max(1, int(np.ceil(height / cell_size)))
        self.buckets = {}

    def _cell_of(self, pos):
        cx = np.clip((pos[:, 0] / self.cell).astype(int), 0, self.cols - 1)
        cy = np.clip((pos[:, 1] / self.cell).astype(int), 0, self.rows - 1)
        return cx, cy

    def build(self, pos):
        self.buckets = {}
        cx, cy = self._cell_of(pos)
        for i, (x, y) in enumerate(zip(cx, cy)):
            self.buckets.setdefault((int(x), int(y)), []).append(i)
        return self

    def neighbors(self, i, pos):
        cx, cy = self._cell_of(pos[i:i + 1])
        x0, y0 = int(cx[0]), int(cy[0])
        out = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                out.extend(self.buckets.get((x0 + dx, y0 + dy), []))
        return [j for j in out if j != i]
