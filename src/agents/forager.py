"""M3 foraging task: a headless episode that scores one neural controller.

The agent has no hand-coded behaviour — a controller (the phenotype of a NEAT
genome) reads the sensors and writes the motors each step:

    sensors (5) -> controller -> motors (2)
      [dL, dC, dR, food_left, food_right]        [turn, throttle]

`dL/dC/dR` are left/centre/right clearance rays (wall + obstacle), normalised to
[0, 1] by `ray_max_dist`; `food_left/right` are two nose points sampling a
food-intensity field summed over the live pellets (the same radial `1/(1+d²/s²)`
falloff as the M1 light field, inlined here for speed). Motors: `turn` in [-1, 1]
scales `max_turn`; `throttle` in [-1, 1] maps to speed.

Fitness is pellets eaten in a fixed horizon — the outcome, not the method. A
pellet respawns at a fresh free spot when eaten, so camping a cluster starves;
the genome has to actually navigate. Runs headless; rendering lives elsewhere.
"""
import math

import numpy as np

from core.config import ForageConfig


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class ForageSimulation:
    n_inputs = 5   # dL, dC, dR, food_left, food_right
    n_outputs = 2  # turn, throttle

    def __init__(self, config: ForageConfig, controller):
        self.cfg = config
        self.controller = controller
        self.rng = np.random.default_rng(config.seed)
        self.centers, self.radii = self._place_obstacles()
        self._obs = [(float(c[0]), float(c[1]), float(r))
                     for c, r in zip(self.centers, self.radii)]  # python list: fast ray loop
        self.pos = np.array([config.width * 0.15, config.height * 0.5], dtype=float)
        self.heading = float(self.rng.uniform(-np.pi, np.pi))
        self.speed = config.min_speed
        self.food = self._place_food(config.n_food)
        self._food_xy = [(float(f[0]), float(f[1])) for f in self.food]  # python mirror
        self.eaten = 0

    # --- world setup -----------------------------------------------------
    def _place_obstacles(self):
        cfg = self.cfg
        centers, radii = [], []
        margin = 80.0
        attempts = 0
        while len(centers) < cfg.n_obstacles and attempts < 2000:
            attempts += 1
            r = self.rng.uniform(cfg.obstacle_min_radius, cfg.obstacle_max_radius)
            c = self.rng.uniform([margin, r], [cfg.width - margin, cfg.height - r])
            if np.hypot(*(c - [cfg.width * 0.15, cfg.height * 0.5])) < r + 90.0:
                continue
            if any(np.hypot(*(c - cc)) < r + rr + 25 for cc, rr in zip(centers, radii)):
                continue
            centers.append(c)
            radii.append(r)
        if not centers:
            return np.zeros((0, 2)), np.zeros(0)
        return np.array(centers), np.array(radii)

    def _free_point(self):
        cfg = self.cfg
        margin = 30.0
        for _ in range(200):
            p = self.rng.uniform([margin, margin], [cfg.width - margin, cfg.height - margin])
            if self.centers.size:
                d = np.hypot(*(self.centers - p).T)
                if np.any(d < self.radii + cfg.food_radius + 8.0):
                    continue
            return p
        return np.array([cfg.width * 0.5, cfg.height * 0.5])

    def _place_food(self, n):
        return np.array([self._free_point() for _ in range(n)])

    # --- sensing ---------------------------------------------------------
    # The hot path runs in plain Python: for a handful of obstacles and food
    # pellets, NumPy's per-call setup dominated the profile, so these tight loops
    # over a few floats are several times faster. Left/centre/right clearances are
    # normalised to [0, 1] by ray_max_dist.
    def _ray_clear(self, ox, oy, dx, dy):
        cfg = self.cfg
        m = cfg.ray_max_dist
        t = m
        if dx > 1e-12:
            t = min(t, (cfg.width - ox) / dx)
        elif dx < -1e-12:
            t = min(t, -ox / dx)
        if dy > 1e-12:
            t = min(t, (cfg.height - oy) / dy)
        elif dy < -1e-12:
            t = min(t, -oy / dy)
        for cx, cy, r in self._obs:
            fx, fy = ox - cx, oy - cy
            b = 2.0 * (dx * fx + dy * fy)
            disc = b * b - 4.0 * (fx * fx + fy * fy - r * r)
            if disc < 0.0:
                continue
            root = math.sqrt(disc)
            tn = (-b - root) * 0.5
            hit = tn if tn > 1e-9 else (-b + root) * 0.5
            if 1e-9 < hit < t:
                t = hit
        return t / m

    def _food_at(self, ox, oy):
        """Summed food intensity at a point — the smooth gradient the nose climbs."""
        s2 = self.cfg.food_scale * self.cfg.food_scale
        total = 0.0
        for fx, fy in self._food_xy:
            dx, dy = ox - fx, oy - fy
            total += 1.0 / (1.0 + (dx * dx + dy * dy) / s2)
        return total

    def sense(self):
        cfg = self.cfg
        h = self.heading
        ox, oy = float(self.pos[0]), float(self.pos[1])
        dL = self._ray_clear(ox, oy, math.cos(h - cfg.ray_spread), math.sin(h - cfg.ray_spread))
        dC = self._ray_clear(ox, oy, math.cos(h), math.sin(h))
        dR = self._ray_clear(ox, oy, math.cos(h + cfg.ray_spread), math.sin(h + cfg.ray_spread))
        lx = ox + math.cos(h - cfg.nose_angle) * cfg.nose_offset
        ly = oy + math.sin(h - cfg.nose_angle) * cfg.nose_offset
        rx = ox + math.cos(h + cfg.nose_angle) * cfg.nose_offset
        ry = oy + math.sin(h + cfg.nose_angle) * cfg.nose_offset
        return [dL, dC, dR, self._food_at(lx, ly), self._food_at(rx, ry)]

    # --- one fixed-timestep update --------------------------------------
    def step(self):
        cfg = self.cfg
        motors = self.controller(self.sense())
        turn = _clamp(motors[0], -1.0, 1.0) * cfg.max_turn
        throttle = (_clamp(motors[1], -1.0, 1.0) + 1.0) * 0.5  # -> [0, 1]
        self.speed = cfg.min_speed + throttle * (cfg.max_speed - cfg.min_speed)

        self.heading += turn
        h = self.heading
        self.pos = self.pos + np.array([np.cos(h), np.sin(h)]) * self.speed
        self._enforce_bounds()
        self._eat()

    def _enforce_bounds(self):
        cfg = self.cfg
        r = cfg.agent_radius
        px = _clamp(float(self.pos[0]), r, cfg.width - r)
        py = _clamp(float(self.pos[1]), r, cfg.height - r)
        best_j, best_gap = -1, 0.0
        for j, (cx, cy, rr) in enumerate(self._obs):
            d = math.hypot(px - cx, py - cy)
            gap = d - rr
            if best_j < 0 or gap < best_gap:
                best_j, best_gap, best_d = j, gap, d
        if best_j >= 0 and best_gap < r and best_d > 1e-9:
            cx, cy, rr = self._obs[best_j]
            scale = (rr + r) / best_d
            px = cx + (px - cx) * scale
            py = cy + (py - cy) * scale
        self.pos[0], self.pos[1] = px, py

    def _eat(self):
        reach2 = (self.cfg.agent_radius + self.cfg.food_radius) ** 2
        px, py = float(self.pos[0]), float(self.pos[1])
        for j, (fx, fy) in enumerate(self._food_xy):
            if (px - fx) ** 2 + (py - fy) ** 2 < reach2:
                self.eaten += 1
                p = self._free_point()             # respawn: keep the agent moving
                self.food[j] = p
                self._food_xy[j] = (float(p[0]), float(p[1]))

    def run(self):
        """Play a whole episode and return the fitness (pellets eaten)."""
        for _ in range(self.cfg.episode_steps):
            self.step()
        return self.eaten
