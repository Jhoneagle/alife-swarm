"""Evolve creatures: a plain GA whose genome is a whole body-plus-brain.

Direct-encoding, mutation-only (bodies don't cross over cleanly): evaluate every
genome by dropping it and measuring how far it locomotes, keep the fittest as
parents, carry a couple of elites, and mutate the rest. Body and controller mutate
together, so selection is free to reshape the skeleton and re-time the muscles at
once. One seeded RNG threads the whole run for reproducibility.
"""
import numpy as np

from creatures.genome import CreatureGenome
from creatures.physics import MassSpringBody


def evaluate(genome, cfg):
    return MassSpringBody(genome, cfg).run()


class CreatureEvolver:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.pop = [CreatureGenome.random(cfg, self.rng) for _ in range(cfg.pop_size)]
        self.champion = None
        self.last_pop = list(self.pop)

    def _evaluate_all(self):
        for g in self.pop:
            g.fitness = evaluate(g, self.cfg)
        self.pop.sort(key=lambda g: g.fitness, reverse=True)
        self.last_pop = list(self.pop)                 # evaluated + sorted (for the gallery)
        if self.champion is None or self.pop[0].fitness > self.champion.fitness:
            self.champion = self.pop[0].copy()
        return self.pop[0].fitness, float(np.mean([g.fitness for g in self.pop]))

    def _reproduce(self):
        cfg = self.cfg
        n_survive = max(2, int(cfg.survival_frac * len(self.pop)))
        survivors = self.pop[:n_survive]
        nxt = [survivors[e].copy() for e in range(min(cfg.elitism, len(survivors)))]
        while len(nxt) < cfg.pop_size:
            parent = survivors[int(self.rng.integers(len(survivors)))]
            nxt.append(parent.copy().mutate(cfg, self.rng))
        self.pop = nxt

    def run(self, on_generation=None):
        """Evolve; return (champion, history, final_evaluated_population)."""
        history = []
        for gen in range(self.cfg.generations):
            best, mean = self._evaluate_all()
            history.append((best, mean))
            if on_generation is not None:
                on_generation(gen, best, mean)
            self._reproduce()
        return self.champion, history, self.last_pop


def gallery_selection(pop, k=6):
    """Pick a few morphologically distinct creatures to draw — the point of the
    gallery is to show that different body plans all learned to move."""
    ranked = sorted(pop, key=lambda g: g.fitness, reverse=True)
    picked, seen = [], set()
    for g in ranked:
        key = (g.n_nodes, g.n_springs)
        if key in seen:
            continue
        seen.add(key)
        picked.append(g)
        if len(picked) >= k:
            return picked
    for g in ranked:                                   # top up if not enough distinct shapes
        if g not in picked:
            picked.append(g)
        if len(picked) >= k:
            break
    return picked
