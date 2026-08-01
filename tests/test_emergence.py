import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402

from core.config import BoidsConfig          # noqa: E402
from core.simulation import BoidsSimulation  # noqa: E402
from metrics.order import alignment_order    # noqa: E402


def test_zero_weights_freeze_velocities_and_order():
    # With every rule weight at zero there is no steering force, so velocities
    # (and therefore the order parameter) must stay exactly constant.
    cfg = BoidsConfig(
        n=80, seed=3,
        weight_alignment=0.0, weight_cohesion=0.0, weight_separation=0.0,
    )
    sim = BoidsSimulation(cfg)
    v0 = sim.vel.copy()
    start = alignment_order(sim.vel)
    for _ in range(50):
        sim.step()
    assert np.allclose(sim.vel, v0)
    assert abs(alignment_order(sim.vel) - start) < 1e-9


def test_strong_alignment_raises_order():
    # From random headings (low order) a strong alignment pull should visibly
    # organize the flock within a few hundred steps.
    cfg = BoidsConfig(
        n=150, seed=4, perception_radius=200.0,
        weight_alignment=3.0, weight_cohesion=0.5, weight_separation=0.5,
    )
    sim = BoidsSimulation(cfg)
    start = alignment_order(sim.vel)
    for _ in range(300):
        sim.step()
    assert alignment_order(sim.vel) > start + 0.2
