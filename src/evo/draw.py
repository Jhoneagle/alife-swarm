"""Draw an evolved genome's topology — the M3 deliverable that makes 'wiring you
never designed' visible. Inputs sit on the left, outputs on the right, hidden
nodes in between (placed by their depth from the inputs). Edge colour encodes
weight sign, thickness its magnitude; disabled genes are faint dashed lines.

matplotlib only — the caller selects the Agg backend for headless export.
"""
import matplotlib.pyplot as plt

INPUT_LABELS = ["dL", "dC", "dR", "foodL", "foodR"]
OUTPUT_LABELS = ["turn", "throttle"]


def _layers(genome):
    """Assign an x-depth to each node: inputs at 0, outputs at the max, hidden by
    longest path from the inputs (a readable left-to-right flow on a DAG)."""
    depth = {n: 0 for n in genome.input_ids()}
    incoming = {}
    for c in genome.connections.values():
        if c.enabled:
            incoming.setdefault(c.out_node, []).append(c.in_node)
    for _ in range(len(genome.node_ids()) + 1):  # relax longest-path over the DAG
        for node, srcs in incoming.items():
            d = max((depth.get(s, 0) for s in srcs), default=0) + 1
            depth[node] = max(depth.get(node, 0), d)
    max_depth = max(depth.values(), default=1)
    for o in genome.output_ids():               # pin outputs to the last column
        depth[o] = max_depth
    return depth, max_depth


def plot_network(genome, path, title="Evolved forager network (M3)"):
    depth, max_depth = _layers(genome)
    columns = {}
    for node in genome.node_ids():
        columns.setdefault(depth[node], []).append(node)

    pos = {}
    for x, nodes in columns.items():
        nodes = sorted(nodes)
        for i, node in enumerate(nodes):
            y = (i + 1) / (len(nodes) + 1)
            pos[node] = (x / max(max_depth, 1), y)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for c in genome.connections.values():
        if c.in_node not in pos or c.out_node not in pos:
            continue
        x0, y0 = pos[c.in_node]
        x1, y1 = pos[c.out_node]
        color = "#5aa0ff" if c.weight >= 0 else "#ff6a6a"
        lw = 0.4 + min(abs(c.weight), 4.0) * 0.7
        if c.enabled:
            ax.plot([x0, x1], [y0, y1], color=color, lw=lw, alpha=0.8, zorder=1)
        else:
            ax.plot([x0, x1], [y0, y1], color="#555", lw=0.6, alpha=0.4,
                    linestyle=":", zorder=1)

    inputs = set(genome.input_ids())
    outputs = set(genome.output_ids())
    for node, (x, y) in pos.items():
        if node == genome.bias_id:
            color, label = "#c9a227", "bias"
        elif node in inputs:
            color, label = "#8ad39e", INPUT_LABELS[node] if node < len(INPUT_LABELS) else str(node)
        elif node in outputs:
            idx = node - (genome.n_inputs + 1)
            color, label = "#f2c14e", OUTPUT_LABELS[idx] if idx < len(OUTPUT_LABELS) else str(node)
        else:
            color, label = "#b58adf", f"h{node}"
        ax.scatter([x], [y], s=520, color=color, edgecolors="#111", zorder=2)
        ax.text(x, y, label, ha="center", va="center", fontsize=8, zorder=3)

    n_hidden = len(genome.hidden)
    n_enabled = sum(1 for c in genome.connections.values() if c.enabled)
    ax.set_title(f"{title}\n{n_hidden} hidden node(s), {n_enabled} active connections")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
