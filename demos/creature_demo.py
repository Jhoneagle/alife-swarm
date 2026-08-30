"""M6 demo: watch an evolved creature locomote, live.

    python demos/creature_demo.py                 # load the saved champion (or evolve one)
    python demos/creature_demo.py --evolve         # force a fresh evolution run

Nothing about the gait is hand-coded: a GA co-evolved the creature's *body* (its
nodes and springs) and its *brain* (per-muscle oscillators) together, selecting
only for distance travelled. Orange springs are muscles, grey ones are struts; the
camera follows the creature and the ground ticks scroll past to show it moving.
`ESC` or close the window to quit.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from _cli import add_creature_args, creature_config_from_args   # noqa: E402
from creatures.genome import CreatureGenome                      # noqa: E402
from creatures.physics import MassSpringBody                     # noqa: E402
from creatures.evolve import CreatureEvolver                     # noqa: E402
from render.creature_view import CreatureView                    # noqa: E402

DEFAULT_CHAMPION = os.path.join(os.path.dirname(__file__), "..", "media", "creature_champion.json")


def get_champion(args, cfg):
    if not args.evolve and os.path.exists(args.champion):
        print(f"loading champion <- {args.champion}")
        with open(args.champion, encoding="utf-8") as handle:
            return CreatureGenome.from_dict(json.load(handle))
    print(f"evolving {cfg.generations} generations (pop {cfg.pop_size})...")
    champ, _, _ = CreatureEvolver(cfg).run(
        on_generation=lambda gen, b, m: print(f"  gen {gen:2d}: best={b:6.2f} mean={m:6.2f}")
    )
    return champ


def main():
    parser = argparse.ArgumentParser(description="Evolved creature demo (ALife/Swarm M6)")
    add_creature_args(parser)
    parser.add_argument("--champion", default=DEFAULT_CHAMPION, help="genome JSON to load")
    parser.add_argument("--evolve", action="store_true", help="ignore any saved champion and evolve fresh")
    args = parser.parse_args()

    cfg = creature_config_from_args(args)
    genome = get_champion(args, cfg)
    view = CreatureView(1000, 480)

    body = MassSpringBody(genome, cfg)
    step = 0
    total = cfg.settle_steps + cfg.episode_steps
    running = True
    while running:
        if view.poll_quit():
            running = False
        body.step()
        step += 1
        if step >= total or not body.alive:            # loop the episode so the demo runs on
            body = MassSpringBody(genome, cfg)
            step = 0
        hud = f"nodes={genome.n_nodes} springs={genome.n_springs}  x={body.com()[0]:7.1f}  [ESC to quit]"
        view.draw(body, hud=hud)
    view.close()


if __name__ == "__main__":
    main()
