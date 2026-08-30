"""The NEAT population loop: speciation, fitness sharing, reproduction.

Kept algorithm-only — it never touches the forage sim. The caller passes a
`fitness_fn(genome) -> float`; everything here is selection and variation:

  1. evaluate every genome
  2. speciate by compatibility distance (a new topology competes only against its
     own kind, so a structural innovation isn't killed before it's optimised)
  3. share fitness within a species and hand each species a slice of the next
     generation proportional to its mean adjusted fitness
  4. carry elites unchanged, breed the rest from the top survivors, mutate

Determinism is a first-class invariant: one seeded RNG is threaded through every
random choice, so the same seed reproduces the same run bit for bit.
"""
import numpy as np

from evo.genome import Genome, InnovationTracker


class Species:
    def __init__(self, representative):
        self.representative = representative
        self.members = []


class NeatPopulation:
    def __init__(self, cfg, n_inputs, n_outputs):
        self.cfg = cfg
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.rng = np.random.default_rng(cfg.seed)
        first_hidden = n_inputs + 1 + n_outputs
        self.tracker = InnovationTracker(first_hidden)
        self.genomes = [
            Genome.minimal(n_inputs, n_outputs, self.tracker, self.rng)
            for _ in range(cfg.pop_size)
        ]
        self.species = []
        self.generation = 0
        self.champion = None

    # --- speciation ------------------------------------------------------
    def _speciate(self):
        for s in self.species:
            s.members = []
        for g in self.genomes:
            placed = False
            for s in self.species:
                if g.distance(s.representative, self.cfg) < self.cfg.compat_threshold:
                    s.members.append(g)
                    placed = True
                    break
            if not placed:
                self.species.append(Species(g))
                self.species[-1].members.append(g)
        # drop extinct species, then re-anchor each on its fittest member
        self.species = [s for s in self.species if s.members]
        for s in self.species:
            s.representative = max(s.members, key=lambda m: m.fitness)

    # --- offspring allocation (fitness sharing) --------------------------
    def _allocate(self):
        means = [np.mean([m.fitness for m in s.members]) for s in self.species]
        total = float(sum(means))
        pop = self.cfg.pop_size
        if total <= 0.0:  # nobody scored — split evenly, remainder to the first
            base = pop // len(self.species)
            counts = [base] * len(self.species)
            counts[0] += pop - base * len(self.species)
            return counts
        exact = [pop * m / total for m in means]
        counts = [int(np.floor(e)) for e in exact]
        leftover = pop - sum(counts)
        order = np.argsort([e - np.floor(e) for e in exact])[::-1]  # largest remainder first
        for i in range(leftover):
            counts[order[i % len(order)]] += 1
        return counts

    # --- reproduction ----------------------------------------------------
    def _breed_one(self, survivors):
        cfg = self.cfg
        if len(survivors) >= 2 and self.rng.random() < cfg.crossover_prob:
            i, j = self.rng.integers(len(survivors), size=2)
            a, b = survivors[i], survivors[j]
            if b.fitness > a.fitness:
                a, b = b, a  # fitter parent first (drives disjoint/excess inheritance)
            child = Genome.crossover(a, b, self.rng)
        else:
            child = survivors[self.rng.integers(len(survivors))].copy()
        return child.mutate(cfg, self.tracker, self.rng)

    def _reproduce(self):
        cfg = self.cfg
        counts = self._allocate()
        next_gen = []
        for s, quota in zip(self.species, counts):
            if quota <= 0:
                continue
            ranked = sorted(s.members, key=lambda m: m.fitness, reverse=True)
            n_survive = max(1, int(np.ceil(cfg.survival_frac * len(ranked))))
            survivors = ranked[:n_survive]
            n_elite = min(cfg.elitism, quota)
            for e in range(n_elite):
                next_gen.append(ranked[e].copy())
            for _ in range(quota - n_elite):
                next_gen.append(self._breed_one(survivors))
        # guarantee the global champion persists even if its species was squeezed out
        if self.champion is not None and len(next_gen) > 0:
            next_gen[0] = self.champion.copy()
        self.genomes = next_gen

    # --- driver ----------------------------------------------------------
    def evaluate(self, fitness_fn):
        for g in self.genomes:
            g.fitness = float(fitness_fn(g))
        gen_best = max(self.genomes, key=lambda m: m.fitness)
        if self.champion is None or gen_best.fitness > self.champion.fitness:
            self.champion = gen_best.copy()
        best = gen_best.fitness
        mean = float(np.mean([g.fitness for g in self.genomes]))
        return best, mean

    def run(self, fitness_fn, on_generation=None):
        """Evolve `cfg.generations` generations; return (champion, history).

        `history` is a list of (best, mean) fitness per generation.
        """
        history = []
        for gen in range(self.cfg.generations):
            self.generation = gen
            best, mean = self.evaluate(fitness_fn)
            self._speciate()
            history.append((best, mean))
            if on_generation is not None:
                on_generation(gen, best, mean, len(self.species))
            self._reproduce()
        return self.champion, history
