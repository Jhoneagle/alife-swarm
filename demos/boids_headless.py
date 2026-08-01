"""Headless M0 run: step the flock with no window and emit the M0 deliverables.

    python demos/boids_headless.py --n 300 --seed 1 --steps 600

Writes (paths relative to the repo root):
  media/boids_seed<seed>.gif        clip of the emerging flock
  media/alignment_seed<seed>.png    alignment order parameter over time
  runs/<timestamp>/config.json      resolved config + seed + git commit
  runs/<timestamp>/metrics.csv      per-step alignment trace
"""
import argparse
import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # render offscreen, no window

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import imageio.v2 as imageio             # noqa: E402
import matplotlib                        # noqa: E402

matplotlib.use("Agg")                    # noqa: E402
import matplotlib.pyplot as plt          # noqa: E402

from _cli import add_boids_args, config_from_args  # noqa: E402
from core.runlog import RunLogger                   # noqa: E402
from core.simulation import BoidsSimulation         # noqa: E402
from metrics.order import alignment_order           # noqa: E402
from render.pygame_view import Renderer             # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description="Headless Boids run with media/plot/log export (ALife/Swarm M0)"
    )
    add_boids_args(parser)
    parser.add_argument("--steps", type=int, default=600, help="simulation steps to run")
    parser.add_argument("--frame-every", type=int, default=2, help="capture one gif frame per N steps")
    parser.add_argument("--fps", type=int, default=30, help="gif playback frame rate")
    parser.add_argument("--media-dir", default="media")
    parser.add_argument("--runs-dir", default="runs")
    args = parser.parse_args()

    cfg = config_from_args(args)
    sim = BoidsSimulation(cfg)
    renderer = Renderer(cfg.width, cfg.height)
    logger = RunLogger(root=args.runs_dir).snapshot_config(cfg)
    os.makedirs(args.media_dir, exist_ok=True)

    frames, steps, orders = [], [], []
    for step in range(1, args.steps + 1):
        sim.step()
        order = alignment_order(sim.vel)
        steps.append(step)
        orders.append(order)
        logger.record(step, alignment=order)
        if step % args.frame_every == 0:
            hud = f"n={cfg.n}  seed={cfg.seed}  step={step}  alignment={order:0.3f}"
            renderer.render(sim.pos, sim.vel, hud=hud)
            frames.append(renderer.to_rgb_array())

    metrics_path = logger.write_metrics()

    gif_path = os.path.join(args.media_dir, f"boids_seed{cfg.seed}.gif")
    imageio.mimsave(gif_path, frames, fps=args.fps)

    plot_path = os.path.join(args.media_dir, f"alignment_seed{cfg.seed}.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(steps, orders, color="#4aa3ff")
    ax.set_xlabel("step")
    ax.set_ylabel("alignment order parameter")
    ax.set_ylim(0, 1)
    ax.set_title(f"Flock alignment over time (n={cfg.n}, seed={cfg.seed})")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)

    print(f"gif     -> {gif_path}  ({len(frames)} frames)")
    print(f"plot    -> {plot_path}")
    print(f"run dir -> {logger.dir}")
    if metrics_path:
        print(f"metrics -> {metrics_path}")
    print(f"final alignment = {orders[-1]:0.3f}")


if __name__ == "__main__":
    main()
