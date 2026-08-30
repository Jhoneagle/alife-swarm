import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402

from core.config import ForageConfig, NeatConfig                    # noqa: E402
from agents.forager import ForageSimulation                          # noqa: E402
from evo.genome import ConnGene, Genome, InnovationTracker           # noqa: E402
from evo.network import FeedForwardNetwork                           # noqa: E402
from evo.neat import NeatPopulation                                  # noqa: E402
from evo.fitness import make_fitness                                 # noqa: E402


def _tracker(n_inputs, n_outputs):
    return InnovationTracker(n_inputs + 1 + n_outputs)


def test_minimal_genome_is_fully_connected():
    # every input (incl. bias) wired to every output, nothing hidden
    g = Genome.minimal(5, 2, _tracker(5, 2), np.random.default_rng(0))
    assert len(g.connections) == (5 + 1) * 2
    assert not g.hidden


def test_network_matches_hand_computation():
    # 2 inputs + bias -> 1 output, known weights: out = tanh(0.5a - 0.25b + 0.1)
    conns = {
        0: ConnGene(0, 3, 0.5, True, 0),
        1: ConnGene(1, 3, -0.25, True, 1),
        2: ConnGene(2, 3, 0.1, True, 2),   # node 2 is the bias (constant 1)
    }
    net = FeedForwardNetwork(Genome(2, 1, conns))
    out = net.activate([1.2, -0.4])
    assert out == [math.tanh(0.5 * 1.2 - 0.25 * -0.4 + 0.1)]


def test_add_node_splits_connection():
    tracker = _tracker(2, 1)
    g = Genome.minimal(2, 1, tracker, np.random.default_rng(1))
    before = len(g.connections)
    assert g.mutate_add_node(tracker, np.random.default_rng(2))
    assert len(g.hidden) == 1
    disabled = [c for c in g.connections.values() if not c.enabled]
    assert len(disabled) == 1                       # the split gene is turned off
    assert len(g.connections) == before + 2         # replaced by two new genes
    # the incoming half of the split carries weight 1 so behaviour is preserved
    hidden_id = next(iter(g.hidden))
    into_hidden = [c for c in g.connections.values() if c.out_node == hidden_id and c.enabled]
    assert into_hidden and into_hidden[0].weight == 1.0


def test_crossover_child_is_valid():
    tracker = _tracker(3, 2)
    rng = np.random.default_rng(3)
    a = Genome.minimal(3, 2, tracker, rng)
    b = a.copy()
    a.mutate_add_node(tracker, rng)
    b.mutate_weights(NeatConfig(), rng)
    child = Genome.crossover(a, b, rng)
    union = set(a.connections) | set(b.connections)
    assert set(child.connections) <= union
    # a compiled child still runs and returns the right number of motors
    out = FeedForwardNetwork(child).activate([0.1, 0.2, 0.3])
    assert len(out) == 2


def test_distance_zero_for_identical_and_grows_with_weights():
    cfg = NeatConfig()
    g = Genome.minimal(3, 2, _tracker(3, 2), np.random.default_rng(4))
    assert g.distance(g.copy(), cfg) == 0.0
    far = g.copy()
    for c in far.connections.values():
        c.weight += 3.0
    assert far.distance(g, cfg) > g.distance(g.copy(), cfg)


def _tiny_run(seed):
    fc = ForageConfig(seed=seed, episode_steps=120, n_food=6)
    nc = NeatConfig(seed=seed, pop_size=12, generations=4, eval_seeds=1)
    pop = NeatPopulation(nc, ForageSimulation.n_inputs, ForageSimulation.n_outputs)
    champ, history = pop.run(make_fitness(fc, nc.eval_seeds))
    return champ, history


def test_evolution_is_deterministic():
    _, h1 = _tiny_run(seed=7)
    _, h2 = _tiny_run(seed=7)
    assert h1 == h2                     # one seeded RNG -> identical run


def test_elitism_keeps_best_monotonic():
    # with an elite carried each generation the best fitness can never drop
    _, history = _tiny_run(seed=1)
    best = [b for (b, m) in history]
    assert all(best[i] <= best[i + 1] for i in range(len(best) - 1))
