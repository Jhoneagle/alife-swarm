"""Fitness glue: score a genome by how much it forages, averaged over layouts.

This is the only place the evolutionary loop meets the task. A genome is compiled
to a network, run through several `ForageSimulation` episodes on *different*
seeded layouts, and scored by the mean pellets eaten. Averaging over layouts is
the anti-overfitting guard the OVERVIEW calls for — a genome that only wins one
lucky map scores poorly on the rest. The seed set is fixed across genomes in a
run, so every genome is judged on the same maps (a fair comparison).
"""
import dataclasses

from agents.forager import ForageSimulation
from evo.network import FeedForwardNetwork


def controller_from_genome(genome):
    """Compile a genome into a `sensors -> motors` callable (its phenotype)."""
    net = FeedForwardNetwork(genome)
    return net.activate


def evaluate_genome(genome, forage_cfg, eval_seeds):
    controller = controller_from_genome(genome)
    total = 0
    for seed in eval_seeds:
        cfg = dataclasses.replace(forage_cfg, seed=seed)
        total += ForageSimulation(cfg, controller).run()
    return total / len(eval_seeds)


def make_fitness(forage_cfg, n_eval_seeds):
    """Return `fitness_fn(genome) -> float` over a fixed set of layout seeds."""
    base = forage_cfg.seed
    eval_seeds = [base + 1 + k for k in range(n_eval_seeds)]

    def fitness_fn(genome):
        return evaluate_genome(genome, forage_cfg, eval_seeds)

    return fitness_fn
