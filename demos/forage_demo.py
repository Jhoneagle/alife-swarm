"""M3 demo: watch a NEAT-evolved controller forage, live.

    python demos/forage_demo.py                 # load the saved champion (or evolve one)
    python demos/forage_demo.py --evolve         # force a fresh evolution run
    python demos/forage_demo.py --generations 15 # shorter evolution when evolving

Nothing about the agent's behaviour is hand-coded — the triangle is driven by a
neural network whose weights *and wiring* were discovered by selection for one
thing only: pellets eaten. If `media/forage_champion.json` exists (written by
forage_headless.py) it is loaded instantly; otherwise a quick run evolves one.

`ESC` or close the window to quit.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from _cli import add_forage_args, forage_config_from_args, neat_config_from_args  # noqa: E402
from agents.forager import ForageSimulation                                       # noqa: E402
from evo.fitness import controller_from_genome, make_fitness                       # noqa: E402
from evo.genome import Genome                                                      # noqa: E402
from evo.neat import NeatPopulation                                                # noqa: E402
from render.forage_view import ForageView                                          # noqa: E402

DEFAULT_CHAMPION = os.path.join(os.path.dirname(__file__), "..", "media", "forage_champion.json")


def get_champion(args):
    if not args.evolve and os.path.exists(args.champion):
        print(f"loading champion <- {args.champion}")
        with open(args.champion, encoding="utf-8") as handle:
            return Genome.from_dict(json.load(handle))
    forage_cfg = forage_config_from_args(args)
    neat_cfg = neat_config_from_args(args)
    print(f"evolving {neat_cfg.generations} generations (pop {neat_cfg.pop_size})...")
    pop = NeatPopulation(neat_cfg, ForageSimulation.n_inputs, ForageSimulation.n_outputs)
    champ, _ = pop.run(
        make_fitness(forage_cfg, neat_cfg.eval_seeds),
        on_generation=lambda g, b, m, s: print(f"  gen {g:2d}: best={b:5.2f} mean={m:5.2f} species={s}"),
    )
    return champ


def main():
    parser = argparse.ArgumentParser(description="NEAT forager demo (ALife/Swarm M3)")
    add_forage_args(parser)
    parser.add_argument("--champion", default=DEFAULT_CHAMPION, help="genome JSON to load")
    parser.add_argument("--evolve", action="store_true", help="ignore any saved champion and evolve fresh")
    args = parser.parse_args()

    genome = get_champion(args)
    controller = controller_from_genome(genome)
    cfg = forage_config_from_args(args)
    view = ForageView(cfg.width, cfg.height)

    sim = ForageSimulation(cfg, controller)
    step = 0
    hud = ""
    running = True
    while running:
        if view.poll_quit():
            running = False
        sim.step()
        step += 1
        if step >= cfg.episode_steps:            # loop the episode so the demo runs on
            sim = ForageSimulation(cfg, controller)
            step = 0
        if step % 4 == 0:
            hud = f"eaten={sim.eaten}  step={step}/{cfg.episode_steps}  [ESC to quit]"
        view.draw(sim, hud=hud)
    view.close()


if __name__ == "__main__":
    main()
