import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import dataclasses  # noqa: E402

import numpy as np  # noqa: E402

from core.config import CreatureConfig                             # noqa: E402
from creatures.genome import CreatureGenome, _connected            # noqa: E402
from creatures.physics import MassSpringBody                       # noqa: E402
from creatures.evolve import CreatureEvolver, evaluate, gallery_selection  # noqa: E402


def test_random_genome_is_valid():
    cfg = CreatureConfig()
    rng = np.random.default_rng(0)
    for _ in range(20):
        g = CreatureGenome.random(cfg, rng)
        assert g.n_nodes >= cfg.init_nodes_min
        assert _connected(g.n_nodes, g.springs)     # a body is one connected piece
        assert g.is_muscle.any()                     # and has at least one muscle


def test_mutation_preserves_invariants():
    cfg = CreatureConfig()
    rng = np.random.default_rng(1)
    g = CreatureGenome.random(cfg, rng)
    for _ in range(300):
        g.mutate(cfg, rng)
        assert g.n_nodes >= 3
        assert _connected(g.n_nodes, g.springs)
        assert g.is_muscle.any()
        assert len(g.springs) == len(g.is_muscle) == len(g.amp) == len(g.phase)


def test_physics_stays_above_ground_and_finite():
    cfg = CreatureConfig(seed=2)
    rng = np.random.default_rng(2)
    body = MassSpringBody(CreatureGenome.random(cfg, rng), cfg)
    for _ in range(400):
        body.step()
        assert np.isfinite(body.pos).all()
        assert np.all(body.pos[:, 1] >= -1e-6)       # the ground is a hard floor


def test_evaluation_is_deterministic():
    cfg = CreatureConfig(seed=3)
    g = CreatureGenome.random(cfg, np.random.default_rng(3))
    assert evaluate(g, cfg) == evaluate(g, cfg)


def test_no_friction_means_no_locomotion():
    # internal muscle oscillation cannot translate the centre of mass on its own —
    # only an external horizontal force can, and friction is the only one here. So
    # with friction switched off, distance must be exactly zero.
    cfg = CreatureConfig()
    frictionless = dataclasses.replace(cfg, friction=0.0)
    rng = np.random.default_rng(7)
    for _ in range(5):
        g = CreatureGenome.random(cfg, rng)
        assert evaluate(g, frictionless) < 1e-6      # only float rounding, not real motion


def test_genome_roundtrips_through_dict():
    cfg = CreatureConfig()
    g = CreatureGenome.random(cfg, np.random.default_rng(4))
    clone = CreatureGenome.from_dict(g.to_dict())
    assert evaluate(clone, cfg) == evaluate(g, cfg)


def _tiny_run(seed):
    cfg = CreatureConfig(seed=seed, pop_size=16, generations=5, episode_steps=150)
    return CreatureEvolver(cfg).run()


def test_evolution_improves_and_is_deterministic():
    champ, history, pop = _tiny_run(seed=1)
    best = [b for b, m in history]
    assert all(best[i] <= best[i + 1] for i in range(len(best) - 1))   # elitism: monotonic
    assert champ.fitness > 0.0                                          # something learned to move
    _, history2, _ = _tiny_run(seed=1)
    assert history == history2                                          # reproducible per seed


def test_gallery_selection_prefers_distinct_shapes():
    _, _, pop = _tiny_run(seed=2)
    picked = gallery_selection(pop, 5)
    shapes = [(g.n_nodes, g.n_springs) for g in picked]
    assert len(shapes) == len(set(shapes)) or len(pop) < 5              # distinct where possible
