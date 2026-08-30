"""M5 quality-diversity: MAP-Elites over foraging controllers, plus an
objective-search baseline for the "objective is the enemy of the objective"
comparison.

The genome, network and forage task are exactly M3's — the only new idea is what
we *keep*. MAP-Elites maintains an archive: a grid over a 2D behaviour descriptor,
holding the highest-fitness genome discovered in each cell. So instead of one
champion it returns an *illuminated map* — the best forager of every movement
style. The objective baseline uses the same genomes, mutation and evaluation but
selects on fitness alone, so its retained solutions collapse into one behaviour
region; the gap in behaviour coverage between the two is the QD story.

Behaviour descriptor per episode (both in [0, 1]):
  bd1 — mean throttle (how fast it moves), bd2 — mean turn magnitude (how wiggly).
"""
import dataclasses

import numpy as np

from agents.forager import ForageSimulation
from evo.genome import Genome, InnovationTracker
from evo.network import FeedForwardNetwork


def evaluate(genome, forage_cfg, eval_seeds):
    """Run the forager and return (fitness, (bd1, bd2)), averaged over layouts."""
    net = FeedForwardNetwork(genome)
    fits, speeds, wiggles = [], [], []
    for seed in eval_seeds:
        cfg = dataclasses.replace(forage_cfg, seed=seed)
        sim = ForageSimulation(cfg, net.activate)
        span = cfg.max_speed - cfg.min_speed
        sp = wig = 0.0
        h_prev = sim.heading
        for _ in range(cfg.episode_steps):
            sim.step()
            sp += (sim.speed - cfg.min_speed) / span                       # throttle in [0, 1]
            d = abs((sim.heading - h_prev + np.pi) % (2 * np.pi) - np.pi)   # turn this step
            wig += min(d / cfg.max_turn, 1.0)
            h_prev = sim.heading
        n = cfg.episode_steps
        fits.append(sim.eaten)
        speeds.append(sp / n)
        wiggles.append(wig / n)
    bd = (float(np.clip(np.mean(speeds), 0, 1)), float(np.clip(np.mean(wiggles), 0, 1)))
    return float(np.mean(fits)), bd


class Archive:
    """The MAP-Elites grid: at most one genome (the fittest seen) per behaviour cell."""
    def __init__(self, resolution):
        self.R = resolution
        self.cells = {}   # (i, j) -> (genome, fitness, bd)

    def _index(self, bd):
        i = min(self.R - 1, int(bd[0] * self.R))
        j = min(self.R - 1, int(bd[1] * self.R))
        return i, j

    def add(self, genome, fitness, bd):
        key = self._index(bd)
        current = self.cells.get(key)
        if current is None or fitness > current[1]:
            self.cells[key] = (genome, fitness, bd)
            return True
        return False

    def coverage(self):
        return len(self.cells) / (self.R * self.R)

    def best(self):
        return max(self.cells.values(), key=lambda v: v[1]) if self.cells else None

    def qd_score(self):
        return float(sum(v[1] for v in self.cells.values()))

    def elites(self):
        return list(self.cells.values())

    def random_elite(self, rng):
        values = list(self.cells.values())
        return values[int(rng.integers(len(values)))]

    def fitness_grid(self):
        grid = np.full((self.R, self.R), np.nan)
        for (i, j), (_, fitness, _) in self.cells.items():
            grid[j, i] = fitness    # row = bd2 (y), col = bd1 (x)
        return grid


def showcase_elites(archive):
    """Pick a few behaviourally distinct elites from the archive to replay — the
    whole point of illumination is that these forage in visibly different styles.
    Returns a list of (label, genome, fitness, bd), de-duplicated."""
    elites = archive.elites()
    if not elites:
        return []
    picks = [
        ("fittest", max(elites, key=lambda e: e[1])),
        ("fast & straight", max(elites, key=lambda e: e[2][0] - e[2][1])),
        ("wiggly", max(elites, key=lambda e: e[2][1])),
        ("slow", min(elites, key=lambda e: e[2][0])),
    ]
    out, seen = [], set()
    for label, (genome, fitness, bd) in picks:
        key = (round(bd[0], 3), round(bd[1], 3), round(fitness, 3))
        if key in seen:
            continue
        seen.add(key)
        out.append((label, genome, fitness, bd))
    return out


def _tracker():
    ni, no = ForageSimulation.n_inputs, ForageSimulation.n_outputs
    return InnovationTracker(ni + 1 + no), ni, no


def _random_genome(neat_cfg, tracker, ni, no, rng):
    g = Genome.minimal(ni, no, tracker, rng)
    for _ in range(int(rng.integers(1, 4))):   # a few mutations so the seed pool is diverse
        g.mutate(neat_cfg, tracker, rng)
    return g


def run_map_elites(forage_cfg, neat_cfg, qd_cfg, on_checkpoint=None):
    """Illuminate the behaviour space. Returns (archive, history) where history is
    a list of (evals, coverage, best_fitness, qd_score)."""
    rng = np.random.default_rng(qd_cfg.seed)
    tracker, ni, no = _tracker()
    eval_seeds = [forage_cfg.seed + 1 + k for k in range(neat_cfg.eval_seeds)]
    archive = Archive(qd_cfg.resolution)
    history = []

    def checkpoint(evals):
        b = archive.best()
        history.append((evals, archive.coverage(), b[1] if b else 0.0, archive.qd_score()))
        if on_checkpoint is not None:
            on_checkpoint("map-elites", evals, archive.coverage(), b[1] if b else 0.0)

    for _ in range(qd_cfg.n_init):
        g = _random_genome(neat_cfg, tracker, ni, no, rng)
        f, bd = evaluate(g, forage_cfg, eval_seeds)
        archive.add(g, f, bd)
    evals = qd_cfg.n_init
    checkpoint(evals)

    for _ in range(qd_cfg.iterations):
        parent = archive.random_elite(rng)[0]
        child = parent.copy().mutate(neat_cfg, tracker, rng)
        f, bd = evaluate(child, forage_cfg, eval_seeds)
        archive.add(child, f, bd)
        evals += 1
        if evals % qd_cfg.checkpoint_every == 0:
            checkpoint(evals)
    return archive, history


def run_objective(forage_cfg, neat_cfg, qd_cfg, on_checkpoint=None):
    """Same genomes, mutation and evaluation — but select on fitness only. A shadow
    archive (never used for selection) measures the behaviour coverage of the
    *retained* population, for a fair coverage comparison. Returns (history, best)."""
    rng = np.random.default_rng(qd_cfg.seed)
    tracker, ni, no = _tracker()
    eval_seeds = [forage_cfg.seed + 1 + k for k in range(neat_cfg.eval_seeds)]
    history = []
    pop = []   # list of (genome, fitness, bd)

    def coverage(members):
        shadow = Archive(qd_cfg.resolution)
        for g, f, bd in members:
            shadow.add(g, f, bd)
        return shadow.coverage()

    def checkpoint(evals):
        best = max(pop, key=lambda m: m[1])
        history.append((evals, coverage(pop), best[1], 0.0))
        if on_checkpoint is not None:
            on_checkpoint("objective", evals, coverage(pop), best[1])

    for _ in range(qd_cfg.n_init):
        g = _random_genome(neat_cfg, tracker, ni, no, rng)
        f, bd = evaluate(g, forage_cfg, eval_seeds)
        pop.append((g, f, bd))
    pop.sort(key=lambda m: m[1], reverse=True)
    pop = pop[:qd_cfg.objective_pop]
    evals = qd_cfg.n_init
    checkpoint(evals)

    for _ in range(qd_cfg.iterations):
        top = pop[:max(1, len(pop) // 2)]                 # truncation selection
        parent = top[int(rng.integers(len(top)))][0]
        child = parent.copy().mutate(neat_cfg, tracker, rng)
        f, bd = evaluate(child, forage_cfg, eval_seeds)
        pop.append((child, f, bd))
        pop.sort(key=lambda m: m[1], reverse=True)
        pop = pop[:qd_cfg.objective_pop]                  # keep only the fittest — behaviour narrows
        evals += 1
        if evals % qd_cfg.checkpoint_every == 0:
            checkpoint(evals)
    best = max(pop, key=lambda m: m[1])
    return history, best
