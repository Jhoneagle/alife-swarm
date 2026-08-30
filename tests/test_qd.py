import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402

from core.config import ForageConfig, NeatConfig, QdConfig     # noqa: E402
from agents.forager import ForageSimulation                     # noqa: E402
from evo.genome import Genome, InnovationTracker                # noqa: E402
from evo.qd import Archive, evaluate, run_map_elites, run_objective  # noqa: E402


def _minimal():
    ni, no = ForageSimulation.n_inputs, ForageSimulation.n_outputs
    tracker = InnovationTracker(ni + 1 + no)
    return Genome.minimal(ni, no, tracker, np.random.default_rng(0))


def test_evaluate_returns_fitness_and_bounded_bd():
    fitness, bd = evaluate(_minimal(), ForageConfig(episode_steps=150), eval_seeds=[1, 2])
    assert fitness >= 0.0
    assert len(bd) == 2
    assert 0.0 <= bd[0] <= 1.0 and 0.0 <= bd[1] <= 1.0


def test_evaluate_is_deterministic():
    g = _minimal()
    a = evaluate(g, ForageConfig(episode_steps=150), eval_seeds=[1, 2])
    b = evaluate(g, ForageConfig(episode_steps=150), eval_seeds=[1, 2])
    assert a == b


def test_archive_keeps_best_per_cell():
    arc = Archive(resolution=10)
    bd = (0.5, 0.5)
    assert arc.add("g_low", 1.0, bd) is True
    assert arc.add("g_hi", 3.0, bd) is True        # higher fitness in same cell wins
    assert arc.add("g_mid", 2.0, bd) is False      # worse than the incumbent
    assert arc.best()[1] == 3.0
    assert len(arc.cells) == 1                      # all three landed in one cell
    assert 0.0 <= arc.coverage() <= 1.0


def _tiny_cfgs():
    fc = ForageConfig(episode_steps=120)
    nc = NeatConfig(eval_seeds=1)
    qc = QdConfig(resolution=10, n_init=40, iterations=100, seed=0, checkpoint_every=50)
    return fc, nc, qc


def test_map_elites_illuminates_more_than_objective():
    # the QD claim: for the same genomes, mutation and eval budget, MAP-Elites keeps
    # far more behavioural diversity than fitness-only selection, which collapses.
    fc, nc, qc = _tiny_cfgs()
    archive, me_hist = run_map_elites(fc, nc, qc)
    obj_hist, _ = run_objective(fc, nc, qc)
    assert me_hist[-1][1] > obj_hist[-1][1]         # final coverage: QD > objective
    assert archive.coverage() > me_hist[0][1]       # coverage grew during illumination


def test_map_elites_is_deterministic():
    fc, nc, qc = _tiny_cfgs()
    a, _ = run_map_elites(fc, nc, qc)
    b, _ = run_map_elites(fc, nc, qc)
    assert a.coverage() == b.coverage()
    assert a.best()[1] == b.best()[1]
