import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402

from core.config import VehicleConfig          # noqa: E402
from agents.vehicle import VehicleSimulation   # noqa: E402


def _obstacle_free(config):
    sim = VehicleSimulation(config)
    sim.centers = np.zeros((0, 2))
    sim.radii = np.zeros(0)
    return sim


def test_same_seed_is_deterministic():
    a = VehicleSimulation(VehicleConfig(seed=5))
    b = VehicleSimulation(VehicleConfig(seed=5))
    for _ in range(200):
        a.step()
        b.step()
    assert np.allclose(a.pos, b.pos)
    assert np.isclose(a.heading, b.heading)


def test_stays_in_bounds():
    cfg = VehicleConfig(seed=2)
    sim = VehicleSimulation(cfg)
    r = cfg.vehicle_radius
    for _ in range(400):
        sim.step()
        assert r - 1e-6 <= sim.pos[0] <= cfg.width - r + 1e-6
        assert r - 1e-6 <= sim.pos[1] <= cfg.height - r + 1e-6


def test_seek_makes_progress_toward_light():
    # No obstacles, seek enabled: the vehicle should end up much nearer the light.
    sim = _obstacle_free(VehicleConfig(seed=1))
    start = sim.light_at_agent()
    for _ in range(500):
        sim.step()
    assert sim.light_at_agent() > start + 0.3


def test_avoid_reduces_collisions():
    # One obstacle planted on the straight path from start to light.
    def run(enable_avoid):
        cfg = VehicleConfig(seed=1, enable_avoid=enable_avoid)
        sim = VehicleSimulation(cfg)
        sim.centers = np.array([[450.0, 300.0]])
        sim.radii = np.array([55.0])
        for _ in range(500):
            sim.step()
        return sim.collisions

    without_avoid = run(enable_avoid=False)
    with_avoid = run(enable_avoid=True)
    assert without_avoid > 0          # driving blind into the obstacle hits it
    assert with_avoid < without_avoid  # the avoid layer keeps it clear
