"""M1 subsumption vehicle: a reactive agent that seeks light and avoids
obstacles with no planner and no world model.

Three competences, arbitrated by fixed priority (Brooks subsumption). The
highest-priority *firing* layer wins each step:

    avoid-obstacle  (survival)  highest — suppresses everything above it
    seek-light      (goal)      turns toward the brighter side (Braitenberg pair)
    wander          (default)   the always-on fallback activity

avoid uses a hysteresis band so it does not chatter on an obstacle's edge, and
ray distances are low-pass filtered for the same reason. Sim runs headless; all
state lives here and rendering is elsewhere.
"""
import numpy as np

from core.config import VehicleConfig
from core.geometry import cast_distance
from core.world import light_intensity


class VehicleSimulation:
    def __init__(self, config: VehicleConfig):
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)
        self.light = np.array([config.light_x, config.light_y], dtype=float)
        self.centers, self.radii = self._place_obstacles()
        self.pos = np.array([config.start_x, config.start_y], dtype=float)
        self.heading = float(config.start_heading)
        self.speed = config.cruise_speed
        self.active_layer = "wander"
        self.collisions = 0
        self._avoiding = False
        self._rays = None  # smoothed (left, center, right) clearances

    def _place_obstacles(self):
        cfg = self.cfg
        centers, radii = [], []
        margin = 100.0
        clear = 90.0  # keep obstacles off the start point and the light
        attempts = 0
        while len(centers) < cfg.n_obstacles and attempts < 2000:
            attempts += 1
            r = self.rng.uniform(cfg.obstacle_min_radius, cfg.obstacle_max_radius)
            c = self.rng.uniform([margin, r], [cfg.width - margin, cfg.height - r])
            if np.hypot(*(c - [cfg.start_x, cfg.start_y])) < r + clear:
                continue
            if np.hypot(*(c - self.light)) < r + clear:
                continue
            if any(np.hypot(*(c - cc)) < r + rr + 20 for cc, rr in zip(centers, radii)):
                continue
            centers.append(c)
            radii.append(r)
        if not centers:
            return np.zeros((0, 2)), np.zeros(0)
        return np.array(centers), np.array(radii)

    # --- sensing helpers -------------------------------------------------
    def _unit(self, angle):
        return np.array([np.cos(angle), np.sin(angle)])

    def _cast(self, angle):
        cfg = self.cfg
        return cast_distance(
            self.pos, self._unit(angle), self.centers, self.radii,
            cfg.width, cfg.height, cfg.ray_max_dist,
        )

    def light_at_agent(self):
        return float(light_intensity(self.pos, self.light, self.cfg.light_scale))

    def distance_to_light(self):
        return float(np.hypot(*(self.pos - self.light)))

    # --- one fixed-timestep update --------------------------------------
    def step(self):
        cfg = self.cfg
        h = self.heading

        # Distance rays: left / center / right, low-pass filtered.
        raw = np.array([
            self._cast(h - cfg.ray_spread),
            self._cast(h),
            self._cast(h + cfg.ray_spread),
        ])
        if self._rays is None:
            self._rays = raw
        else:
            a = cfg.sensor_lowpass
            self._rays = a * raw + (1.0 - a) * self._rays
        dL, dC, dR = self._rays

        # Braitenberg light sensors: two points splayed ahead of the body.
        left_pt = self.pos + self._unit(h - cfg.light_sensor_angle) * cfg.light_sensor_offset
        right_pt = self.pos + self._unit(h + cfg.light_sensor_angle) * cfg.light_sensor_offset
        iL = float(light_intensity(left_pt, self.light, cfg.light_scale))
        iR = float(light_intensity(right_pt, self.light, cfg.light_scale))

        turn = 0.0
        speed = cfg.cruise_speed
        layer = None

        # Layer 0 — avoid (hysteresis so it commits, then releases with room).
        clearance = min(dL, dC, dR)
        if self._avoiding:
            if clearance > cfg.avoid_release:
                self._avoiding = False
        elif clearance < cfg.avoid_threshold:
            self._avoiding = True
        if cfg.enable_avoid and self._avoiding:
            if abs(dR - dL) < 1e-3:
                turn = cfg.avoid_turn  # head-on: deterministic tie-break
            else:
                turn = np.sign(dR - dL) * cfg.avoid_turn  # steer to the roomier side
            speed = cfg.avoid_speed
            layer = "avoid"

        # Layer 2 — seek light (turn toward the brighter sensor).
        if layer is None and cfg.enable_seek and max(iL, iR) > cfg.seek_threshold:
            turn = cfg.seek_gain * (iR - iL)
            layer = "seek"

        # Layer 1 — wander (default).
        if layer is None and cfg.enable_wander:
            turn = self.rng.uniform(-cfg.wander_turn, cfg.wander_turn)
            layer = "wander"

        if layer is None:
            layer = "idle"
        self.active_layer = layer

        turn = float(np.clip(turn, -cfg.max_turn, cfg.max_turn))
        self.heading = h + turn
        self.speed = speed
        self.pos = self.pos + self._unit(self.heading) * speed
        self._enforce_bounds_and_collisions()

    def _enforce_bounds_and_collisions(self):
        cfg = self.cfg
        r = cfg.vehicle_radius
        collided = False

        x = float(np.clip(self.pos[0], r, cfg.width - r))
        y = float(np.clip(self.pos[1], r, cfg.height - r))
        if x != self.pos[0] or y != self.pos[1]:
            collided = True
        self.pos = np.array([x, y])

        if self.centers.size:
            d = np.hypot(*(self.centers - self.pos).T)
            if np.any(d < self.radii + r):
                collided = True
                j = int(np.argmin(d - self.radii))
                if d[j] > 1e-9:
                    push = (self.pos - self.centers[j]) / d[j]
                    self.pos = self.centers[j] + push * (self.radii[j] + r)

        if collided:
            self.collisions += 1
