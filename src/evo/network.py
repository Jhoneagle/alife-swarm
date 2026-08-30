"""Genotype -> phenotype: compile a genome into a runnable feed-forward network.

The genome guarantees a DAG (its `add_connection` refuses cycles), so we can
resolve nodes in dependency order once at build time and then evaluate the graph
in a single sweep per step. Inputs pass through; the bias node is a constant 1;
hidden and output nodes apply `tanh`. This is the callable the forage sim drives.
"""
import math


class FeedForwardNetwork:
    def __init__(self, genome):
        self.input_ids = list(genome.input_ids())
        self.bias_id = genome.bias_id
        self.output_ids = list(genome.output_ids())
        # incoming edges per node, enabled only
        self.incoming = {n: [] for n in genome.node_ids()}
        for c in genome.connections.values():
            if c.enabled:
                self.incoming[c.out_node].append((c.in_node, c.weight))
        self.order = self._topo_order(genome)

    def _topo_order(self, genome):
        """Evaluation order: a node is ready once all its inputs are resolved."""
        resolved = set(self.input_ids)          # inputs + bias are given
        order = []
        pending = [n for n in genome.node_ids() if n not in resolved]
        while pending:
            progressed = False
            still = []
            for n in pending:
                if all(src in resolved for src, _ in self.incoming[n]):
                    resolved.add(n)
                    order.append(n)
                    progressed = True
                else:
                    still.append(n)
            pending = still
            if not progressed:                  # unreachable node (no path from inputs)
                order.extend(pending)
                break
        return order

    def activate(self, sensors):
        values = {}
        for i, node in enumerate(self.input_ids):
            values[node] = 1.0 if node == self.bias_id else float(sensors[i])
        for node in self.order:
            total = 0.0
            for src, w in self.incoming[node]:
                total += values.get(src, 0.0) * w
            values[node] = math.tanh(total)
        return [values.get(o, 0.0) for o in self.output_ids]
