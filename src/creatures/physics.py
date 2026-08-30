"""Hand-rolled 2D mass-spring physics — the world a creature's body lives in.

Point masses fall under gravity, springs pull them together/apart (Hooke + a
damping term so it doesn't blow up), and muscles drive some springs' rest lengths
with a sine wave. On ground contact a node stops sinking and loses horizontal
speed to friction — that asymmetry is what a good gait exploits to move. The step
is semi-implicit Euler, fully vectorized over springs; a NaN (an unstable body)
kills the creature so evolution simply scores it zero.

The controller is open-loop: rest_length_s(t) = L0_s · (1 + amp_s · sin(phase_s +
2π·freq·t)). No sensing — the *body* turns that shared oscillation into locomotion.
"""
import numpy as np


class MassSpringBody:
    def __init__(self, genome, cfg):
        self.cfg = cfg
        self.pos = genome.nodes.copy()
        self.pos[:, 1] -= self.pos[:, 1].min()          # sit the lowest node on y=0...
        self.pos[:, 1] += cfg.start_height              # ...then lift by the drop height
        self.vel = np.zeros_like(self.pos)
        self.springs = genome.springs
        self.is_muscle = genome.is_muscle
        self.amp = genome.amp * genome.is_muscle        # amplitude only where actuated
        self.phase = genome.phase
        self.freq = genome.freq
        i, j = self.springs[:, 0], self.springs[:, 1]
        self.rest0 = np.linalg.norm(genome.nodes[j] - genome.nodes[i], axis=1) + 1e-9
        self.t = 0
        self.alive = True

    def com(self):
        return self.pos.mean(axis=0)

    def step(self):
        cfg = self.cfg
        p, v = self.pos, self.vel
        i, j = self.springs[:, 0], self.springs[:, 1]

        force = np.zeros_like(p)
        force[:, 1] -= cfg.gravity * cfg.mass                       # gravity

        d = p[j] - p[i]
        length = np.linalg.norm(d, axis=1) + 1e-9
        direction = d / length[:, None]
        rest = self.rest0 * (1.0 + self.amp * np.sin(self.phase + 2 * np.pi * self.freq * self.t))
        rel_v = np.sum((v[j] - v[i]) * direction, axis=1)
        fmag = cfg.stiffness * (length - rest) + cfg.spring_damping * rel_v
        fvec = fmag[:, None] * direction
        np.add.at(force, i, fvec)                                   # i pulled toward j when stretched
        np.add.at(force, j, -fvec)

        v += (force / cfg.mass) * cfg.dt
        v *= (1.0 - cfg.air_damping)
        p += v * cfg.dt

        contact = p[:, 1] < 0.0                                     # ground at y = 0
        p[contact, 1] = 0.0
        v[contact, 1] = np.maximum(v[contact, 1], 0.0)             # don't sink through
        v[contact, 0] *= (1.0 - cfg.friction)                     # friction lets a gait bite
        self.t += 1

        if not np.isfinite(p).all():
            self.alive = False

    def run(self):
        """Drop, settle, then measure absolute horizontal distance travelled."""
        cfg = self.cfg
        for _ in range(cfg.settle_steps):
            self.step()
            if not self.alive:
                return 0.0
        start_x = self.com()[0]
        for _ in range(cfg.episode_steps):
            self.step()
            if not self.alive:
                return 0.0
        return abs(float(self.com()[0] - start_x))
