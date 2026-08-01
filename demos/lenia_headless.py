"""Headless M2 run: evolve a Lenia field with no window and emit the deliverables.

    python demos/lenia_headless.py --seed 1 --steps 400

Writes (paths relative to the repo root):
  media/lenia_seed<seed>.gif       the evolving field
  media/lenia_mass_seed<seed>.png  total mass (the order parameter) over time
  runs/<timestamp>/config.json     resolved config + seed + git commit
  runs/<timestamp>/metrics.csv     per-step mass trace
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import imageio.v2 as imageio             # noqa: E402
import matplotlib                        # noqa: E402

matplotlib.use("Agg")                    # noqa: E402
import matplotlib.pyplot as plt          # noqa: E402

from _cli import add_lenia_args, lenia_config_from_args  # noqa: E402
from ca.lenia import Lenia                                # noqa: E402
from core.runlog import RunLogger                         # noqa: E402
from metrics.field import mass                            # noqa: E402
from render.lenia_view import colorize                    # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description="Headless Lenia run with media/plot/log export (ALife/Swarm M2)"
    )
    add_lenia_args(parser)
    parser.add_argument("--steps", type=int, default=400, help="simulation steps to run")
    parser.add_argument("--frame-every", type=int, default=2, help="capture one gif frame per N steps")
    parser.add_argument("--fps", type=int, default=30, help="gif playback frame rate")
    parser.add_argument("--media-dir", default="media")
    parser.add_argument("--runs-dir", default="runs")
    args = parser.parse_args()

    cfg = lenia_config_from_args(args)
    sim = Lenia(cfg)
    logger = RunLogger(root=args.runs_dir).snapshot_config(cfg)
    os.makedirs(args.media_dir, exist_ok=True)

    frames, steps, masses = [colorize(sim.grid)], [0], [mass(sim.grid)]
    logger.record(0, mass=masses[0])
    for step in range(1, args.steps + 1):
        sim.step()
        m = mass(sim.grid)
        steps.append(step)
        masses.append(m)
        logger.record(step, mass=m)
        if step % args.frame_every == 0:
            frames.append(colorize(sim.grid))

    metrics_path = logger.write_metrics()

    gif_path = os.path.join(args.media_dir, f"lenia_seed{cfg.seed}.gif")
    imageio.mimsave(gif_path, frames, fps=args.fps)

    plot_path = os.path.join(args.media_dir, f"lenia_mass_seed{cfg.seed}.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(steps, masses, color="#d1519a")
    ax.set_xlabel("step")
    ax.set_ylabel("total mass (sum of cells)")
    ax.set_title(f"Lenia mass over time (mu={cfg.growth_mu}, sigma={cfg.growth_sigma})")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)

    print(f"gif     -> {gif_path}  ({len(frames)} frames)")
    print(f"plot    -> {plot_path}")
    print(f"run dir -> {logger.dir}")
    if metrics_path:
        print(f"metrics -> {metrics_path}")
    print(f"mass: start={masses[0]:0.1f}  end={masses[-1]:0.1f}  min={min(masses):0.1f}  max={max(masses):0.1f}")


if __name__ == "__main__":
    main()
