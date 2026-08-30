"""M5 demo: replay a few behaviourally distinct elites from the MAP-Elites archive,
so you can *see* what illumination bought — the same task solved in visibly
different styles.

    python demos/qd_demo.py                 # load the saved showcase (or illuminate one)
    python demos/qd_demo.py --evolve         # force a fresh MAP-Elites run first

Each elite forages in turn; the HUD names its style (fittest / fast & straight /
wiggly / slow) and its behaviour descriptor. If `media/qd_showcase.json` exists
(written by qd_headless.py) it loads instantly; otherwise a quick archive is
illuminated first. `ESC` or close the window to quit.
"""
import argparse
import dataclasses
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from _cli import (add_qd_args, qd_config_from_args,           # noqa: E402
                  qd_forage_config_from_args, qd_neat_config_from_args)
from agents.forager import ForageSimulation                    # noqa: E402
from evo.fitness import controller_from_genome                 # noqa: E402
from evo.genome import Genome                                  # noqa: E402
from evo.qd import run_map_elites, showcase_elites             # noqa: E402
from render.forage_view import ForageView                      # noqa: E402

DEFAULT_SHOWCASE = os.path.join(os.path.dirname(__file__), "..", "media", "qd_showcase.json")


def get_showcase(args):
    if not args.evolve and os.path.exists(args.showcase):
        print(f"loading showcase <- {args.showcase}")
        with open(args.showcase, encoding="utf-8") as handle:
            data = json.load(handle)
        return [(e["label"], Genome.from_dict(e["genome"]), e["fitness"], tuple(e["bd"]))
                for e in data]
    forage_cfg = qd_forage_config_from_args(args)
    neat_cfg = qd_neat_config_from_args(args)
    qd_cfg = qd_config_from_args(args)
    print(f"illuminating archive ({qd_cfg.n_init} init + {qd_cfg.iterations} iters)...")
    archive, _ = run_map_elites(
        forage_cfg, neat_cfg, qd_cfg,
        on_checkpoint=lambda k, e, c, b: print(f"  evals={e:4d} coverage={c*100:5.1f}% best={b:5.2f}"),
    )
    return showcase_elites(archive)


def main():
    parser = argparse.ArgumentParser(description="MAP-Elites showcase demo (ALife/Swarm M5)")
    add_qd_args(parser)
    parser.add_argument("--showcase", default=DEFAULT_SHOWCASE, help="showcase JSON to load")
    parser.add_argument("--evolve", action="store_true", help="ignore any saved showcase and illuminate fresh")
    args = parser.parse_args()

    elites = get_showcase(args)
    if not elites:
        print("no elites to show")
        return
    # replay on the first evaluation layout (seed + 1), the map the archive was
    # scored on, so each style forages as it was illuminated rather than on an
    # unseen layout it may not generalise to
    cfg = dataclasses.replace(qd_forage_config_from_args(args), seed=args.seed + 1)
    view = ForageView(cfg.width, cfg.height)

    idx = 0
    label, genome, fitness, bd = elites[idx]
    sim = ForageSimulation(cfg, controller_from_genome(genome))
    step = 0
    running = True
    while running:
        if view.poll_quit():
            running = False
        sim.step()
        step += 1
        if step >= cfg.episode_steps:                          # next elite in the showcase
            idx = (idx + 1) % len(elites)
            label, genome, fitness, bd = elites[idx]
            sim = ForageSimulation(cfg, controller_from_genome(genome))
            step = 0
        hud = (f"[{idx+1}/{len(elites)}] {label}  bd=({bd[0]:.2f},{bd[1]:.2f})  "
               f"fitness={fitness:.1f}  eaten={sim.eaten}  [ESC]")
        view.draw(sim, hud=hud)
    view.close()


if __name__ == "__main__":
    main()
