"""The creature genome: a 2D body plan *and* its muscle controller, both evolved.

A genome is point-mass nodes, springs linking them, and per-spring muscle
parameters. Mutation edits body and brain together — jitter a node, add/remove a
node or spring, toggle a spring into a muscle, perturb a muscle's amplitude/phase,
or shift the global gait frequency. The graph is kept connected and always has at
least one muscle, so every genome builds into a physical, actuated creature.
"""
import numpy as np


def _connected(n_nodes, springs):
    if n_nodes <= 1:
        return True
    adj = {k: [] for k in range(n_nodes)}
    for a, b in springs:
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))
    seen, stack = {0}, [0]
    while stack:
        x = stack.pop()
        for y in adj[x]:
            if y not in seen:
                seen.add(y)
                stack.append(y)
    return len(seen) == n_nodes


class CreatureGenome:
    def __init__(self, nodes, springs, is_muscle, amp, phase, freq):
        self.nodes = np.asarray(nodes, dtype=float).reshape(-1, 2)
        self.springs = np.asarray(springs, dtype=int).reshape(-1, 2)
        self.is_muscle = np.asarray(is_muscle, dtype=bool).reshape(-1)
        self.amp = np.asarray(amp, dtype=float).reshape(-1)
        self.phase = np.asarray(phase, dtype=float).reshape(-1)
        self.freq = float(freq)
        self.fitness = 0.0

    @property
    def n_nodes(self):
        return len(self.nodes)

    @property
    def n_springs(self):
        return len(self.springs)

    def copy(self):
        g = CreatureGenome(self.nodes.copy(), self.springs.copy(), self.is_muscle.copy(),
                           self.amp.copy(), self.phase.copy(), self.freq)
        g.fitness = self.fitness
        return g

    # --- construction ----------------------------------------------------
    @classmethod
    def random(cls, cfg, rng):
        n = int(rng.integers(cfg.init_nodes_min, cfg.init_nodes_max + 1))
        nodes = rng.uniform(-cfg.node_spread, cfg.node_spread, (n, 2))
        # spanning tree first (guarantees a connected body), then a few extra springs
        springs = []
        for k in range(1, n):
            j = int(np.argmin(np.linalg.norm(nodes[:k] - nodes[k], axis=1)))
            springs.append((j, k))
        have = {tuple(sorted(s)) for s in springs}
        extra = [(a, b) for a in range(n) for b in range(a + 1, n) if (a, b) not in have]
        rng.shuffle(extra)
        springs.extend(extra[:int(cfg.extra_spring_frac * len(springs))])
        springs = np.array(springs, dtype=int)

        m = len(springs)
        is_muscle = rng.random(m) < cfg.muscle_prob
        if not is_muscle.any():
            is_muscle[int(rng.integers(m))] = True
        amp = rng.uniform(0.1, cfg.amp_max, m)
        phase = rng.uniform(0, 2 * np.pi, m)
        freq = float(rng.uniform(cfg.freq_min, cfg.freq_max))
        return cls(nodes, springs, is_muscle, amp, phase, freq)

    # --- structural mutation helpers -------------------------------------
    def _add_node(self, cfg, rng):
        base = self.nodes[int(rng.integers(self.n_nodes))]
        p = base + rng.normal(0, cfg.node_jitter_scale * 2, 2)
        self.nodes = np.vstack([self.nodes, p])
        new = self.n_nodes - 1
        order = np.argsort(np.linalg.norm(self.nodes[:new] - p, axis=1))
        k = min(2, new)
        add = [(int(order[t]), new) for t in range(k)]
        self.springs = np.vstack([self.springs, add])
        self.is_muscle = np.concatenate([self.is_muscle, rng.random(k) < cfg.muscle_prob])
        self.amp = np.concatenate([self.amp, rng.uniform(0.1, cfg.amp_max, k)])
        self.phase = np.concatenate([self.phase, rng.uniform(0, 2 * np.pi, k)])

    def _remove_node(self, cfg, rng):
        k = int(rng.integers(self.n_nodes))
        keep = ~np.any(self.springs == k, axis=1)
        springs = self.springs[keep]
        springs = np.where(springs > k, springs - 1, springs)   # reindex around the hole
        if not _connected(self.n_nodes - 1, springs) or len(springs) < self.n_nodes - 2:
            return
        muscle = self.is_muscle[keep]
        if not muscle.any():
            return
        self.nodes = np.delete(self.nodes, k, axis=0)
        self.springs, self.is_muscle = springs, muscle
        self.amp, self.phase = self.amp[keep], self.phase[keep]

    def _add_spring(self, cfg, rng):
        have = {tuple(sorted(map(int, s))) for s in self.springs}
        options = [(a, b) for a in range(self.n_nodes) for b in range(a + 1, self.n_nodes)
                   if (a, b) not in have]
        if not options:
            return
        a, b = options[int(rng.integers(len(options)))]
        self.springs = np.vstack([self.springs, [a, b]])
        self.is_muscle = np.concatenate([self.is_muscle, [rng.random() < cfg.muscle_prob]])
        self.amp = np.concatenate([self.amp, [rng.uniform(0.1, cfg.amp_max)]])
        self.phase = np.concatenate([self.phase, [rng.uniform(0, 2 * np.pi)]])

    def _remove_spring(self, rng):
        if self.n_springs <= self.n_nodes - 1:
            return
        s = int(rng.integers(self.n_springs))
        keep = np.ones(self.n_springs, dtype=bool)
        keep[s] = False
        if not _connected(self.n_nodes, self.springs[keep]):
            return
        if not self.is_muscle[keep].any():
            return
        self.springs, self.is_muscle = self.springs[keep], self.is_muscle[keep]
        self.amp, self.phase = self.amp[keep], self.phase[keep]

    # --- mutation --------------------------------------------------------
    def mutate(self, cfg, rng):
        if rng.random() < cfg.node_jitter_prob:
            self.nodes[int(rng.integers(self.n_nodes))] += rng.normal(0, cfg.node_jitter_scale, 2)
        if rng.random() < cfg.add_node_prob and self.n_nodes < 12:
            self._add_node(cfg, rng)
        if rng.random() < cfg.remove_node_prob and self.n_nodes > cfg.init_nodes_min:
            self._remove_node(cfg, rng)
        if rng.random() < cfg.add_spring_prob:
            self._add_spring(cfg, rng)
        if rng.random() < cfg.remove_spring_prob:
            self._remove_spring(rng)
        if rng.random() < cfg.toggle_muscle_prob and self.n_springs > 1:
            s = int(rng.integers(self.n_springs))
            self.is_muscle[s] = not self.is_muscle[s]
            if not self.is_muscle.any():
                self.is_muscle[s] = True
        if rng.random() < cfg.muscle_perturb_prob and self.is_muscle.any():
            mi = np.nonzero(self.is_muscle)[0]
            s = int(mi[int(rng.integers(len(mi)))])
            self.amp[s] = float(np.clip(self.amp[s] + rng.normal(0, cfg.muscle_perturb_scale),
                                        0.05, cfg.amp_max))
            self.phase[s] = float((self.phase[s] + rng.normal(0, 0.5)) % (2 * np.pi))
        if rng.random() < cfg.freq_perturb_prob:
            self.freq = float(np.clip(self.freq + rng.normal(0, cfg.freq_perturb_scale),
                                      cfg.freq_min, cfg.freq_max))
        return self

    # --- serialisation ---------------------------------------------------
    def to_dict(self):
        return {
            "nodes": self.nodes.tolist(),
            "springs": self.springs.tolist(),
            "is_muscle": self.is_muscle.astype(int).tolist(),
            "amp": self.amp.tolist(),
            "phase": self.phase.tolist(),
            "freq": self.freq,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(data["nodes"], data["springs"], np.array(data["is_muscle"], dtype=bool),
                   data["amp"], data["phase"], data["freq"])
