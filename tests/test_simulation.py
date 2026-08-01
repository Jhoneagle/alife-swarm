import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402

from core.config import BoidsConfig          # noqa: E402
from core.simulation import BoidsSimulation  # noqa: E402


def test_speed_is_capped():
    cfg = BoidsConfig(n=50, seed=1)
    sim = BoidsSimulation(cfg)
    for _ in range(20):
        sim.step()
    speeds = np.linalg.norm(sim.vel, axis=1)
    assert np.all(speeds <= cfg.max_speed + 1e-6)


def test_stays_in_bounds():
    cfg = BoidsConfig(n=50, seed=2)
    sim = BoidsSimulation(cfg)
    for _ in range(20):
        sim.step()
    assert np.all((sim.pos[:, 0] >= 0) & (sim.pos[:, 0] < cfg.width))
    assert np.all((sim.pos[:, 1] >= 0) & (sim.pos[:, 1] < cfg.height))


def test_same_seed_is_deterministic():
    a = BoidsSimulation(BoidsConfig(n=30, seed=7))
    b = BoidsSimulation(BoidsConfig(n=30, seed=7))
    for _ in range(10):
        a.step()
        b.step()
    assert np.allclose(a.pos, b.pos)
