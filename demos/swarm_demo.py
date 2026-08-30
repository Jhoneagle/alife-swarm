"""M4 demo: an ant swarm forages between nest and food, live.

    python demos/swarm_demo.py
    python demos/swarm_demo.py --no-pheromone    # kill the trails -> random search

No ant knows the route. Each follows two local rules — lay a pheromone, steer up
the other pheromone's gradient — and a trail self-organises in the shared field
between the blue nest and the green food. Warm wash = home trail, green = food
trail; ants turn yellow while carrying. The HUD's delivered count is the colony's
collective output. `ESC` or close the window to quit.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from _cli import add_swarm_args, swarm_config_from_args   # noqa: E402
from swarm.ants import AntSwarm                            # noqa: E402
from render.swarm_view import SwarmView                    # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Stigmergic ant swarm demo (ALife/Swarm M4)")
    add_swarm_args(parser)
    args = parser.parse_args()

    cfg = swarm_config_from_args(args)
    sim = AntSwarm(cfg)
    view = SwarmView(cfg.width, cfg.height)

    step = 0
    hud = ""
    running = True
    while running:
        if view.poll_quit():
            running = False
        sim.step()
        step += 1
        if step % 5 == 0:
            hud = (f"delivered={sim.delivered}  carrying={sim.carrying_count()}  "
                   f"step={step}  [ESC to quit]")
        view.draw(sim, hud=hud)
    view.close()


if __name__ == "__main__":
    main()
