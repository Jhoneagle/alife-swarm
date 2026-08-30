import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402

from core.config import SwarmConfig            # noqa: E402
from swarm.ants import AntSwarm                 # noqa: E402
from swarm.pheromone import PheromoneField      # noqa: E402


def test_pheromone_evaporates():
    # with no fresh deposit the field must fade toward zero (forgetting)
    f = PheromoneField(100, 100, 5, evaporation=0.05, diffusion=0.0, field_max=1e9)
    f.deposit(f.home, np.array([[50.0, 50.0]]), 10.0)
    before = f.home.sum()
    f.step()
    assert f.home.sum() < before


def test_pheromone_diffuses_to_neighbours():
    f = PheromoneField(100, 100, 5, evaporation=0.0, diffusion=0.3, field_max=1e9)
    f.deposit(f.food, np.array([[50.0, 50.0]]), 10.0)
    gy, gx = f.grid_index(np.array([[50.0, 50.0]]))
    assert f.food[gy[0], gx[0] + 1] == 0.0          # neighbour empty before diffusion
    f.step()
    assert f.food[gy[0], gx[0] + 1] > 0.0           # deposit has spread into it


def test_field_is_capped():
    f = PheromoneField(100, 100, 5, evaporation=0.0, diffusion=0.0, field_max=5.0)
    f.deposit(f.home, np.array([[50.0, 50.0]]), 100.0)
    f.step()
    assert f.home.max() <= 5.0 + 1e-9


def test_ants_stay_in_bounds():
    cfg = SwarmConfig(seed=2, n_ants=80)
    sim = AntSwarm(cfg)
    for _ in range(400):
        sim.step()
        assert np.all(sim.pos[:, 0] >= 0.0) and np.all(sim.pos[:, 0] <= cfg.width)
        assert np.all(sim.pos[:, 1] >= 0.0) and np.all(sim.pos[:, 1] <= cfg.height)


def test_deterministic_same_seed():
    a = AntSwarm(SwarmConfig(seed=5, n_ants=100))
    b = AntSwarm(SwarmConfig(seed=5, n_ants=100))
    for _ in range(300):
        a.step()
        b.step()
    assert np.allclose(a.pos, b.pos)
    assert a.delivered == b.delivered


def test_stigmergy_beats_random_search():
    # the emergence claim: the pheromone trail lets the colony forage far more than
    # the same ants doing random search. A small, close nest/food layout so the
    # trail connects quickly; summed over seeds so it isn't luck.
    def total(enable, seed):
        cfg = SwarmConfig(
            seed=seed, n_ants=120, episode_steps=600, cell=4.0,
            width=420.0, height=300.0, nest_x=70.0, nest_y=150.0,
            food_x=350.0, food_y=150.0, food_radius=30.0, nest_radius=24.0,
            enable_pheromone=enable, enable_deposit=enable,
        )
        return AntSwarm(cfg).run()

    on = sum(total(True, s) for s in (1, 2))
    off = sum(total(False, s) for s in (1, 2))
    assert on > off
