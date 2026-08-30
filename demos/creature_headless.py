"""Headless M6 run: evolve creatures with no window and emit the M6 deliverables.

    python demos/creature_headless.py --seed 0

Writes (paths relative to the repo root):
  media/creature_seed<seed>.gif          the champion creature locomoting (camera follows it)
  media/creature_gallery_seed<seed>.png  body plans of several distinct evolved creatures
  media/creature_fitness_seed<seed>.png  best + mean distance travelled over generations
  media/creature_champion.json           the champion genome (the demo replays it)
  runs/<timestamp>/                       resolved config + per-generation best / mean distance

The gallery is the point: different body plans all discovered how to move — the
body does part of the control, so the same kind of oscillator becomes a different
gait on a different skeleton.
"""
import argparse
import dataclasses
import json
import math
import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # render offscreen, no window

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import imageio.v2 as imageio             # noqa: E402
import matplotlib                        # noqa: E402
import numpy as np                       # noqa: E402

matplotlib.use("Agg")                    # noqa: E402
import matplotlib.pyplot as plt          # noqa: E402

from _cli import add_creature_args, creature_config_from_args   # noqa: E402
from core.runlog import RunLogger                                # noqa: E402
from creatures.physics import MassSpringBody                     # noqa: E402
from creatures.evolve import CreatureEvolver, gallery_selection  # noqa: E402
from render.creature_view import CreatureRenderer                # noqa: E402


def draw_gallery(creatures, cfg, path):
    # draw each creature in its *settled* posture on the ground (its real functional
    # form), not the pre-drop rest pose, which reads as a meaningless stick
    cols = 3
    rows = max(1, math.ceil(len(creatures) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.0))
    axes = np.array(axes).reshape(-1)
    for ax, g in zip(axes, creatures):
        body = MassSpringBody(g, cfg)
        for _ in range(cfg.settle_steps):
            body.step()
        pos = body.pos.copy()
        pos[:, 0] -= body.com()[0]                  # centre horizontally, keep the ground at y=0
        for s in range(g.n_springs):
            i, j = g.springs[s]
            ax.plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]],
                    color="#f0825a" if g.is_muscle[s] else "#9aa2ae",
                    lw=3 if g.is_muscle[s] else 1.5, zorder=2)
        ax.scatter(pos[:, 0], pos[:, 1], color="#e6e8ee", edgecolors="#111", s=55, zorder=3)
        ax.axhline(0.0, color="#3a3d46", lw=2, zorder=1)   # the ground
        ax.set_title(f"dist={g.fitness:.0f}   {g.n_nodes} nodes / {g.n_springs} springs", fontsize=9)
        ax.set_aspect("equal")
        ax.set_ylim(-2, max(6, pos[:, 1].max() + 2))
        ax.axis("off")
    for ax in axes[len(creatures):]:
        ax.axis("off")
    fig.suptitle("Evolved creatures, settled on the ground (orange = muscle)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def render_locomotion(genome, cfg, args):
    body = MassSpringBody(genome, cfg)
    renderer = CreatureRenderer(1000, 480)
    frames = []
    for step in range(1, cfg.settle_steps + cfg.episode_steps + 1):
        body.step()
        if step % args.frame_every == 0:
            hud = f"champion  nodes={genome.n_nodes} springs={genome.n_springs}  x={body.com()[0]:7.1f}"
            renderer.render(body, hud=hud)
            frames.append(renderer.to_rgb_array())
    return frames


def main():
    parser = argparse.ArgumentParser(
        description="Headless evolved-creature run with media/plot/log export (M6)"
    )
    add_creature_args(parser)
    parser.add_argument("--frame-every", type=int, default=3, help="capture one gif frame per N steps")
    parser.add_argument("--fps", type=int, default=30, help="gif playback frame rate")
    parser.add_argument("--gallery", type=int, default=6, help="how many body plans to draw")
    parser.add_argument("--media-dir", default="media")
    parser.add_argument("--runs-dir", default="runs")
    args = parser.parse_args()

    cfg = creature_config_from_args(args)
    os.makedirs(args.media_dir, exist_ok=True)
    logger = RunLogger(root=args.runs_dir).snapshot_config(cfg)

    def on_gen(gen, best, mean):
        logger.record(gen, best=best, mean=mean)
        print(f"gen {gen:2d}: best={best:7.2f} mean={mean:7.2f}")

    champion, history, final_pop = CreatureEvolver(cfg).run(on_generation=on_gen)
    metrics_path = logger.write_metrics()

    champ_path = os.path.join(args.media_dir, "creature_champion.json")
    with open(champ_path, "w", encoding="utf-8") as handle:
        json.dump(champion.to_dict(), handle, indent=2)

    gallery = gallery_selection(final_pop, args.gallery)
    gallery_path = os.path.join(args.media_dir, f"creature_gallery_seed{cfg.seed}.png")
    draw_gallery(gallery, cfg, gallery_path)

    fit_path = os.path.join(args.media_dir, f"creature_fitness_seed{cfg.seed}.png")
    gens = list(range(len(history)))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(gens, [h[0] for h in history], color="#f2c14e", label="best")
    ax.plot(gens, [h[1] for h in history], color="#8ad39e", label="population mean")
    ax.set_xlabel("generation")
    ax.set_ylabel("distance locomoted")
    ax.set_title(f"Evolved locomotion (seed={cfg.seed}, pop={cfg.pop_size})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fit_path, dpi=120)
    plt.close(fig)

    gif_path = os.path.join(args.media_dir, f"creature_seed{cfg.seed}.gif")
    frames = render_locomotion(champion, cfg, args)
    imageio.mimsave(gif_path, frames, fps=args.fps)

    print(f"gif     -> {gif_path}  ({len(frames)} frames)")
    print(f"gallery -> {gallery_path}")
    print(f"fitness -> {fit_path}")
    print(f"champion-> {champ_path}")
    print(f"run dir -> {logger.dir}")
    if metrics_path:
        print(f"metrics -> {metrics_path}")
    print(f"champion: {champion.n_nodes} nodes, {champion.n_springs} springs, "
          f"distance={champion.fitness:.2f}")


if __name__ == "__main__":
    main()
