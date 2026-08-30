"""The NEAT genome: the genotype that mutation and crossover act on.

A genome is a set of node genes and connection genes. Every structural mutation
(a new connection, or a node splitting an existing connection) is stamped with an
*innovation number* by a shared `InnovationTracker`, so the same change made in
two genomes lines up — that historical marking is what lets crossover align two
different topologies and what the compatibility distance counts.

Node id layout is fixed so inputs/outputs are recognisable without extra state:

    0 .. n_inputs-1      sensor inputs
    n_inputs             bias (constant 1.0)
    n_inputs+1 ..        outputs (n_outputs of them)
    higher               hidden nodes (allocated by the tracker)

The wiring is kept feed-forward: `add_connection` refuses any edge that would
close a cycle, so the phenotype network is always a DAG.
"""
from dataclasses import dataclass


@dataclass
class ConnGene:
    in_node: int
    out_node: int
    weight: float
    enabled: bool
    innovation: int


class InnovationTracker:
    """Hands out stable innovation numbers and hidden-node ids for one run.

    Keyed by structure, so a mutation that recurs (same edge, or same connection
    split) reuses its original number instead of inventing a fresh one — the
    invariant NEAT crossover relies on.
    """
    def __init__(self, first_node_id):
        self._conn = {}                 # (in, out) -> innovation
        self._split = {}                # split connection innovation -> (node_id, in_innov, out_innov)
        self._next_innov = 0
        self._next_node = first_node_id

    def connection(self, in_node, out_node):
        key = (in_node, out_node)
        if key not in self._conn:
            self._conn[key] = self._next_innov
            self._next_innov += 1
        return self._conn[key]

    def split(self, conn_innovation):
        if conn_innovation not in self._split:
            node_id = self._next_node
            self._next_node += 1
            in_innov = self._next_innov
            out_innov = self._next_innov + 1
            self._next_innov += 2
            self._split[conn_innovation] = (node_id, in_innov, out_innov)
        return self._split[conn_innovation]


class Genome:
    def __init__(self, n_inputs, n_outputs, connections=None, hidden=None):
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        # connections keyed by innovation for O(1) alignment in crossover/distance
        self.connections = {} if connections is None else dict(connections)
        self.hidden = set() if hidden is None else set(hidden)
        self.fitness = 0.0

    # --- node-id helpers -------------------------------------------------
    @property
    def bias_id(self):
        return self.n_inputs

    def input_ids(self):
        return range(self.n_inputs + 1)            # sensors + bias

    def output_ids(self):
        start = self.n_inputs + 1
        return range(start, start + self.n_outputs)

    def node_ids(self):
        return list(self.input_ids()) + list(self.output_ids()) + sorted(self.hidden)

    # --- construction ----------------------------------------------------
    @classmethod
    def minimal(cls, n_inputs, n_outputs, tracker, rng):
        """A fully-connected input->output perceptron — NEAT's starting point."""
        g = cls(n_inputs, n_outputs)
        for i in list(g.input_ids()):
            for o in list(g.output_ids()):
                innov = tracker.connection(i, o)
                g.connections[innov] = ConnGene(i, o, float(rng.normal(0, 1)), True, innov)
        return g

    def copy(self):
        # deep-copy the genes: mutation edits ConnGene in place, so a shared
        # reference would let a mutated descendant corrupt its ancestor (and the
        # carried elite/champion). Each genome must own its connection objects.
        conns = {
            inn: ConnGene(c.in_node, c.out_node, c.weight, c.enabled, c.innovation)
            for inn, c in self.connections.items()
        }
        clone = Genome(self.n_inputs, self.n_outputs, conns, self.hidden)
        clone.fitness = self.fitness
        return clone

    # --- structural queries ----------------------------------------------
    def _reaches(self, src, dst):
        """Can `src` reach `dst` following enabled + disabled edges? (cycle guard)"""
        stack, seen = [src], set()
        while stack:
            n = stack.pop()
            if n == dst:
                return True
            for c in self.connections.values():
                if c.in_node == n and c.out_node not in seen:
                    seen.add(c.out_node)
                    stack.append(c.out_node)
        return False

    # --- mutation --------------------------------------------------------
    def mutate_weights(self, cfg, rng):
        for c in self.connections.values():
            if rng.random() < cfg.weight_perturb_prob:
                c.weight += float(rng.normal(0, cfg.weight_perturb_scale))
            else:
                c.weight = float(rng.normal(0, 1))

    def mutate_add_connection(self, tracker, rng):
        outs = list(self.output_ids()) + sorted(self.hidden)
        sources = list(self.input_ids()) + sorted(self.hidden)
        rng.shuffle(sources)
        rng.shuffle(outs)
        existing = {(c.in_node, c.out_node) for c in self.connections.values()}
        for a in sources:
            for b in outs:
                if a == b or b in self.input_ids():
                    continue
                if (a, b) in existing or self._reaches(b, a):  # keep it a DAG
                    continue
                innov = tracker.connection(a, b)
                self.connections[innov] = ConnGene(a, b, float(rng.normal(0, 1)), True, innov)
                return True
        return False

    def mutate_add_node(self, tracker, rng):
        enabled = [c for c in self.connections.values() if c.enabled]
        if not enabled:
            return False
        c = enabled[int(rng.integers(len(enabled)))]
        node_id, in_innov, out_innov = tracker.split(c.innovation)
        c.enabled = False
        self.hidden.add(node_id)
        # in->new carries weight 1, new->out carries the old weight: behaviour is
        # preserved the step the node appears, then free to diverge.
        self.connections[in_innov] = ConnGene(c.in_node, node_id, 1.0, True, in_innov)
        self.connections[out_innov] = ConnGene(node_id, c.out_node, c.weight, True, out_innov)
        return True

    def mutate(self, cfg, tracker, rng):
        if rng.random() < cfg.weight_mutate_prob:
            self.mutate_weights(cfg, rng)
        if rng.random() < cfg.add_conn_prob:
            self.mutate_add_connection(tracker, rng)
        if rng.random() < cfg.add_node_prob:
            self.mutate_add_node(tracker, rng)
        return self

    # --- crossover & distance --------------------------------------------
    @staticmethod
    def crossover(parent_a, parent_b, rng):
        """Align by innovation; matching genes inherited at random, disjoint/excess
        genes taken from the fitter parent (`parent_a` by caller convention)."""
        child = Genome(parent_a.n_inputs, parent_a.n_outputs)
        for innov, ca in parent_a.connections.items():
            cb = parent_b.connections.get(innov)
            src = ca if (cb is None or rng.random() < 0.5) else cb
            gene = ConnGene(src.in_node, src.out_node, src.weight, src.enabled, innov)
            if not ca.enabled or (cb is not None and not cb.enabled):
                if rng.random() < 0.75:      # a gene disabled in either parent tends to stay off
                    gene.enabled = False
            child.connections[innov] = gene
            for node in (gene.in_node, gene.out_node):
                if node not in child.input_ids() and node not in child.output_ids():
                    child.hidden.add(node)
        return child

    def distance(self, other, cfg):
        a, b = self.connections, other.connections
        keys = set(a) | set(b)
        if not keys:
            return 0.0
        matching, weight_diff, disjoint_excess = 0, 0.0, 0
        max_a = max(a) if a else -1
        max_b = max(b) if b else -1
        for k in keys:
            if k in a and k in b:
                matching += 1
                weight_diff += abs(a[k].weight - b[k].weight)
            else:
                disjoint_excess += 1
        n = max(len(a), len(b), 1)
        w = (weight_diff / matching) if matching else 0.0
        # excess vs disjoint aren't split out here (same coefficient default); both
        # are the innovation-mismatch term, normalised by the larger genome.
        return cfg.c_disjoint * disjoint_excess / n + cfg.c_weight * w

    # --- serialisation (champion is saved so the demo can replay it) -----
    def to_dict(self):
        return {
            "n_inputs": self.n_inputs,
            "n_outputs": self.n_outputs,
            "hidden": sorted(self.hidden),
            "connections": [
                [c.in_node, c.out_node, c.weight, c.enabled, c.innovation]
                for c in self.connections.values()
            ],
        }

    @classmethod
    def from_dict(cls, data):
        conns = {
            int(inn): ConnGene(int(i), int(o), float(w), bool(e), int(inn))
            for (i, o, w, e, inn) in data["connections"]
        }
        return cls(data["n_inputs"], data["n_outputs"], conns, data.get("hidden"))
