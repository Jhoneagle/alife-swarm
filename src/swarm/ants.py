"""M4 stigmergic ant swarm: many identical agents, no leader, no map.

Every ant runs the same two local rules each step:

  1. Deposit — a *searching* ant lays 'home' pheromone (it came from the nest);
     a *carrying* ant lays 'food' pheromone (it came from food).
  2. Steer — sample the *other* field at three points ahead (left/centre/right)
     and turn toward the strongest, plus a little random wander. Searching ants
     climb the food gradient; carrying ants climb the home gradient.

Carrying ants also path-integrate a home vector (a capped turn toward the nest),
the way real ants do — so returns are reliable and the food trail only has to
*optimise* the route, not find it. Pick-up (reaching food) and drop-off (reaching
the nest) flip an ant's state and turn it around. From these purely local
interactions a reinforcing trail self-organises between nest and food and the
colony's delivery rate climbs — a route no single ant represents. Fully vectorized
over ants; runs headless.
"""
import numpy as np

from core.config import SwarmConfig
from swarm.pheromone import PheromoneField


class AntSwarm:
    def __init__(self, config: SwarmConfig):
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)
        self.field = PheromoneField(
            config.width, config.height, config.cell,
            config.evaporation, config.diffusion, config.field_max,
        )
        self.nest = np.array([config.nest_x, config.nest_y], dtype=float)
        self.food = np.array([config.food_x, config.food_y], dtype=float)
        # all ants start at the nest, searching, facing outward at random
        n = config.n_ants
        self.pos = np.tile(self.nest, (n, 1)).astype(float)
        self.heading = self.rng.uniform(-np.pi, np.pi, n)
        self.carrying = np.zeros(n, dtype=bool)
        # deposit strength fades since an ant last touched its source; reset to 1 on
        # every pickup/drop so the trail it lays is strongest near where it started.
        self.strength = np.ones(n)
        self.delivered = 0

    # --- sensing ---------------------------------------------------------
    def _target_at(self, angle_offset):
        """Sample each ant's *target* field at a sensor splayed by angle_offset."""
        cfg = self.cfg
        a = self.heading + angle_offset
        pts = self.pos + np.stack([np.cos(a), np.sin(a)], axis=1) * cfg.sensor_dist
        home_v = self.field.sample(self.field.home, pts)
        food_v = self.field.sample(self.field.food, pts)
        # carrying ants steer home; searching ants steer to food
        return np.where(self.carrying, home_v, food_v)

    def _homing_turn(self):
        """A capped turn toward the nest, applied to carrying ants only. Local
        path integration (an ant's running home vector), not a global map — it
        guarantees returns so the food trail is free to *optimise*, not rescue."""
        cfg = self.cfg
        to_nest = self.nest - self.pos
        desired = np.arctan2(to_nest[:, 1], to_nest[:, 0])
        diff = (desired - self.heading + np.pi) % (2 * np.pi) - np.pi   # wrap to [-pi, pi]
        homing = np.clip(diff, -cfg.homing_gain, cfg.homing_gain)
        return np.where(self.carrying, homing, 0.0)

    # --- one fixed-timestep update --------------------------------------
    def step(self):
        cfg = self.cfg
        n = cfg.n_ants

        if cfg.enable_pheromone:
            left = self._target_at(-cfg.sensor_angle)
            center = self._target_at(0.0)
            right = self._target_at(+cfg.sensor_angle)
            turn = np.where((left > center) & (left >= right), -cfg.max_turn,
                            np.where((right > center) & (right > left), cfg.max_turn, 0.0))
        else:
            turn = np.zeros(n)                     # ablation: ignore the field, just wander
        turn = turn + self._homing_turn()          # carriers get pulled toward the nest
        turn = turn + self.rng.uniform(-cfg.wander, cfg.wander, n)
        self.heading = self.heading + turn

        if cfg.enable_deposit:
            amount = cfg.deposit * self.strength
            searching = ~self.carrying
            self.field.deposit(self.field.home, self.pos[searching], amount[searching])
            self.field.deposit(self.field.food, self.pos[self.carrying], amount[self.carrying])
        self.strength *= cfg.deposit_decay

        self.pos = self.pos + np.stack([np.cos(self.heading), np.sin(self.heading)], axis=1) * cfg.speed
        self._reflect_bounds()
        self._pickup_and_drop()
        self.field.step()

    def _reflect_bounds(self):
        cfg = self.cfg
        m = 2.0
        x, y = self.pos[:, 0], self.pos[:, 1]
        hit_x = (x < m) | (x > cfg.width - m)
        hit_y = (y < m) | (y > cfg.height - m)
        self.heading[hit_x] = np.pi - self.heading[hit_x]      # reflect off vertical walls
        self.heading[hit_y] = -self.heading[hit_y]             # reflect off horizontal walls
        np.clip(x, m, cfg.width - m, out=x)
        np.clip(y, m, cfg.height - m, out=y)

    def _pickup_and_drop(self):
        cfg = self.cfg
        d_food = np.hypot(*(self.pos - self.food).T)
        picked = (~self.carrying) & (d_food < cfg.food_radius)
        self.carrying[picked] = True
        self.heading[picked] += np.pi                          # turn around, head back
        self.strength[picked] = 1.0                            # now lay a fresh food trail from here

        d_nest = np.hypot(*(self.pos - self.nest).T)
        dropped = self.carrying & (d_nest < cfg.nest_radius)
        self.delivered += int(dropped.sum())
        self.carrying[dropped] = False
        self.heading[dropped] += np.pi
        self.strength[dropped] = 1.0                           # and a fresh home trail on the way out

    # --- metrics ---------------------------------------------------------
    def carrying_count(self):
        return int(self.carrying.sum())

    def trail_strength(self):
        """A scalar order parameter: how concentrated the food trail is (its 95th
        percentile). Rises as a diffuse search sharpens into a committed route."""
        return float(np.percentile(self.field.food, 95))

    def run(self):
        """Play a whole episode and return total food delivered to the nest."""
        for _ in range(self.cfg.episode_steps):
            self.step()
        return self.delivered
