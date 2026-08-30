"""Headless M3 run: evolve a foraging controller with no window and emit the M3
deliverables.

    python demos/forage_headless.py --seed 0 --generations 40

Writes (paths relative to the repo root):
  media/forage_seed<seed>.gif           the evolved champion foraging on an unseen map
  media/forage_fitness_seed<seed>.png   best + mean fitness over generations
  media/forage_network_seed<seed>.png   the champion's evolved topology
  media/forage_champion.json            the champion genome (the demo loads this)
  runs/<timestamp>/config.json          resolved configs + seed + git commit
  runs/<timestamp>/metrics.csv          per-generation best / mean / species count

The champion is rendered on the base `--seed` layout, which is NOT one of the
evaluation seeds (those are seed+1..seed+eval_seeds) — an honestly unseen map.
"""
import argparse
import dataclasses
import json
import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # render offscreen, no window

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import imageio.v2 as imageio             # noqa: E402
import matplotlib                        # noqa: E402

matplotlib.use("Agg")                    # noqa: E402
import matplotlib.pyplot as plt          # noqa: E402

from _cli import add_forage_args, forage_config_from_args, neat_config_from_args  # noqa: E402
from agents.forager import ForageSimulation                                       # noqa: E402
from evo.draw import plot_network                                                 # noqa: E402
from evo.fitness import controller_from_genome, make_fitness                       # noqa: E402
from evo.neat import NeatPopulation                                               # noqa: E402
from render.forage_view import ForageRenderer                                     # noqa: E402


def evolve(forage_cfg, neat_cfg, logger):
    pop = NeatPopulation(neat_cfg, ForageSimulation.n_inputs, ForageSimulation.n_outputs)
    history = []

    def on_gen(gen, best, mean, species):
        history.append((gen, best, mean, species))
        logger.record(gen, best=best, mean=mean, species=species)
        print(f"gen {gen:2d}: best={best:5.2f} mean={mean:5.2f} species={species}")

    champion, _ = pop.run(make_fitness(forage_cfg, neat_cfg.eval_seeds), on_generation=on_gen)
    return champion, history


def render_episode(forage_cfg, controller, args):
    """Play the champion on the base-seed (unseen) layout and capture gif frames."""
    sim = ForageSimulation(forage_cfg, controller)
    renderer = ForageRenderer(forage_cfg.width, forage_cfg.height)
    frames = []
    for step in range(1, forage_cfg.episode_steps + 1):
        sim.step()
        if step % args.frame_every == 0:
            hud = f"eaten={sim.eaten}  step={step}/{forage_cfg.episode_steps}"
            renderer.render(sim, hud=hud)
            frames.append(renderer.to_rgb_array())
    return frames, sim.eaten


def main():
    parser = argparse.ArgumentParser(
        description="Headless NEAT foraging run with media/plot/log export (M3)"
    )
    add_forage_args(parser)
    parser.add_argument("--frame-every", type=int, default=2, help="capture one gif frame per N steps")
    parser.add_argument("--fps", type=int, default=30, help="gif playback frame rate")
    parser.add_argument("--media-dir", default="media")
    parser.add_argument("--runs-dir", default="runs")
    args = parser.parse_args()

    forage_cfg = forage_config_from_args(args)
    neat_cfg = neat_config_from_args(args)
    os.makedirs(args.media_dir, exist_ok=True)

    from core.runlog import RunLogger
    logger = RunLogger(root=args.runs_dir)
    logger.snapshot_config({**dataclasses.asdict(forage_cfg),
                            **{f"neat_{k}": v for k, v in dataclasses.asdict(neat_cfg).items()}})

    champion, history = evolve(forage_cfg, neat_cfg, logger)
    metrics_path = logger.write_metrics()

    # champion genome -> JSON (the interactive demo loads this)
    champ_path = os.path.join(args.media_dir, "forage_champion.json")
    with open(champ_path, "w", encoding="utf-8") as handle:
        json.dump(champion.to_dict(), handle, indent=2)

    # fitness-over-generations plot (the M3 order parameter)
    gens = [h[0] for h in history]
    best = [h[1] for h in history]
    mean = [h[2] for h in history]
    fit_path = os.path.join(args.media_dir, f"forage_fitness_seed{forage_cfg.seed}.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(gens, best, color="#f2c14e", label="best")
    ax.plot(gens, mean, color="#8ad39e", label="population mean")
    ax.set_xlabel("generation")
    ax.set_ylabel("fitness (pellets eaten)")
    ax.set_title(f"NEAT foraging fitness (seed={forage_cfg.seed}, pop={neat_cfg.pop_size})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fit_path, dpi=120)
    plt.close(fig)

    # champion topology
    net_path = os.path.join(args.media_dir, f"forage_network_seed{forage_cfg.seed}.png")
    plot_network(champion, net_path)

    # champion foraging clip
    frames, eaten = render_episode(forage_cfg, controller_from_genome(champion), args)
    gif_path = os.path.join(args.media_dir, f"forage_seed{forage_cfg.seed}.gif")
    imageio.mimsave(gif_path, frames, fps=args.fps)

    print(f"gif     -> {gif_path}  ({len(frames)} frames)")
    print(f"fitness -> {fit_path}")
    print(f"network -> {net_path}")
    print(f"champion-> {champ_path}")
    print(f"run dir -> {logger.dir}")
    if metrics_path:
        print(f"metrics -> {metrics_path}")
    print(f"champion: {len(champion.hidden)} hidden node(s), "
          f"{len(champion.connections)} connections, best fitness={champion.fitness:.2f}")
    print(f"champion ate {eaten} on the unseen seed-{forage_cfg.seed} map")


if __name__ == "__main__":
    main()
