import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402

from core.config import ForageConfig          # noqa: E402
from agents.forager import ForageSimulation   # noqa: E402


def _null_controller(sensors):
    return [0.0, 1.0]                          # straight ahead, full throttle


def _seeker_controller(sensors):
    # turn toward the brighter food nose (foodR - foodL); no learning, just a probe
    dL, dC, dR, food_left, food_right = sensors
    return [5.0 * (food_right - food_left), 1.0]


def test_deterministic_same_seed():
    a = ForageSimulation(ForageConfig(seed=5), _seeker_controller)
    b = ForageSimulation(ForageConfig(seed=5), _seeker_controller)
    for _ in range(300):
        a.step()
        b.step()
    assert np.allclose(a.pos, b.pos)
    assert a.eaten == b.eaten


def test_stays_in_bounds():
    cfg = ForageConfig(seed=2)
    sim = ForageSimulation(cfg, _seeker_controller)
    r = cfg.agent_radius
    for _ in range(400):
        sim.step()
        assert r - 1e-6 <= sim.pos[0] <= cfg.width - r + 1e-6
        assert r - 1e-6 <= sim.pos[1] <= cfg.height - r + 1e-6


def test_sense_shape_and_range():
    sim = ForageSimulation(ForageConfig(seed=1), _seeker_controller)
    s = sim.sense()
    assert len(s) == ForageSimulation.n_inputs
    for clear in s[:3]:                        # normalised clearance rays
        assert 0.0 <= clear <= 1.0
    assert all(v >= 0.0 for v in s[3:])        # food intensities are non-negative


def test_food_seeking_beats_null():
    # the task must be learnable: a controller that climbs the food gradient should
    # out-eat one that ignores it. Averaged over layouts so it isn't luck.
    seeker = sum(ForageSimulation(ForageConfig(seed=s), _seeker_controller).run()
                 for s in range(6))
    null = sum(ForageSimulation(ForageConfig(seed=s), _null_controller).run()
               for s in range(6))
    assert seeker > null
