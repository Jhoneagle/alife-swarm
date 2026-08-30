"""Headless M4 run: drive the ant swarm with no window and emit the M4 deliverables.

    python demos/swarm_headless.py --seed 1 --episode-steps 1500

Writes (paths relative to the repo root):
  media/swarm_seed<seed>.gif             the pheromone trail self-organising between nest and food
  media/swarm_delivered_seed<seed>.png   food delivered over time, stigmergy vs a random-search control
  runs/<timestamp>/config.json           resolved config + seed + git commit
  runs/<timestamp>/metrics.csv           per-step delivered / carrying / trail strength

The plot overlays two runs on the same layout — pheromone on vs off — so the
collective gain from the trail (a route no single ant represents) is the gap
between the curves.
"""
import argparse
import dataclasses
import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # render offscreen, no window

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import imageio.v2 as imageio             # noqa: E402
import matplotlib                        # noqa: E402

matplotlib.use("Agg")                    # noqa: E402
import matplotlib.pyplot as plt          # noqa: E402

from _cli import add_swarm_args, swarm_config_from_args      # noqa: E402
from swarm.ants import AntSwarm                               # noqa: E402
from core.runlog import RunLogger                             # noqa: E402
from render.swarm_view import SwarmRenderer                   # noqa: E402


def run(cfg, args, renderer=None, logger=None):
    """Play an episode; capture gif frames if a renderer is given, log if a logger
    is given. Returns (frames, delivered_series)."""
    sim = AntSwarm(cfg)
    frames, delivered = [], []
    for step in range(1, cfg.episode_steps + 1):
        sim.step()
        delivered.append(sim.delivered)
        if logger is not None:
            logger.record(step, delivered=sim.delivered,
                          carrying=sim.carrying_count(), trail=sim.trail_strength())
        if renderer is not None and step % args.frame_every == 0:
            hud = f"delivered={sim.delivered}  carrying={sim.carrying_count()}  step={step}"
            renderer.render(sim, hud=hud)
            frames.append(renderer.to_rgb_array())
    return frames, delivered


def main():
    parser = argparse.ArgumentParser(
        description="Headless stigmergic-swarm run with media/plot/log export (M4)"
    )
    add_swarm_args(parser)
    parser.add_argument("--frame-every", type=int, default=5, help="capture one gif frame per N steps")
    parser.add_argument("--fps", type=int, default=30, help="gif playback frame rate")
    parser.add_argument("--media-dir", default="media")
    parser.add_argument("--runs-dir", default="runs")
    args = parser.parse_args()

    cfg = swarm_config_from_args(args)
    os.makedirs(args.media_dir, exist_ok=True)

    renderer = SwarmRenderer(cfg.width, cfg.height)
    logger = RunLogger(root=args.runs_dir).snapshot_config(cfg)
    frames, delivered_on = run(cfg, args, renderer=renderer, logger=logger)
    metrics_path = logger.write_metrics()

    # ablation control on the same layout: no pheromone -> random search
    off_cfg = dataclasses.replace(cfg, enable_pheromone=False, enable_deposit=False)
    _, delivered_off = run(off_cfg, args)

    gif_path = os.path.join(args.media_dir, f"swarm_seed{cfg.seed}.gif")
    imageio.mimsave(gif_path, frames, fps=args.fps)

    plot_path = os.path.join(args.media_dir, f"swarm_delivered_seed{cfg.seed}.png")
    steps = range(1, cfg.episode_steps + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(steps, delivered_on, color="#8ad39e", label="stigmergy (pheromone on)")
    ax.plot(steps, delivered_off, color="#c46a6a", label="random search (pheromone off)")
    ax.set_xlabel("step")
    ax.set_ylabel("food delivered to nest (cumulative)")
    ax.set_title(f"Collective foraging (seed={cfg.seed}, {cfg.n_ants} ants)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)

    print(f"gif     -> {gif_path}  ({len(frames)} frames)")
    print(f"plot    -> {plot_path}")
    print(f"run dir -> {logger.dir}")
    if metrics_path:
        print(f"metrics -> {metrics_path}")
    print(f"delivered: stigmergy={delivered_on[-1]}  random-search={delivered_off[-1]}  "
          f"({delivered_on[-1] / max(delivered_off[-1], 1):.1f}x)")


if __name__ == "__main__":
    main()
