"""M0 demo: watch a flock emerge from three local rules.

    python demos/boids_demo.py --n 300 --seed 1
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from _cli import add_boids_args, config_from_args  # noqa: E402
from core.simulation import BoidsSimulation         # noqa: E402
from metrics.order import alignment_order           # noqa: E402
from render.pygame_view import PygameView           # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Boids flocking demo (ALife/Swarm M0)")
    add_boids_args(parser)
    args = parser.parse_args()

    cfg = config_from_args(args)
    sim = BoidsSimulation(cfg)
    view = PygameView(cfg.width, cfg.height)

    step = 0
    hud = ""
    running = True
    while running:
        if view.poll_quit():
            running = False
        sim.step()
        step += 1
        if step % 10 == 0:
            order = alignment_order(sim.vel)
            hud = f"n={cfg.n}  step={step}  alignment={order:0.3f}  [ESC to quit]"
        view.draw(sim.pos, sim.vel, hud=hud)
    view.close()


if __name__ == "__main__":
    main()
