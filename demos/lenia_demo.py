"""M2 demo: watch a Lenia field self-organize, live.

    python demos/lenia_demo.py --seed 1

A random soup condenses into a lattice of ring-shaped structures — order from a
single local convolution rule, no design. Perturb the growth window to move
between death and life:

    python demos/lenia_demo.py --growth-sigma 0.012   # too narrow -> dies out
    python demos/lenia_demo.py --growth-sigma 0.028   # alive (default)

`ESC` or close the window to quit.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from _cli import add_lenia_args, lenia_config_from_args  # noqa: E402
from ca.lenia import Lenia                                # noqa: E402
from render.lenia_view import LeniaView                   # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Lenia continuous CA demo (ALife/Swarm M2)")
    add_lenia_args(parser)
    args = parser.parse_args()

    cfg = lenia_config_from_args(args)
    sim = Lenia(cfg)
    view = LeniaView(cfg.width, cfg.height)

    running = True
    while running:
        if view.poll_quit():
            running = False
        sim.step()
        view.draw(sim.grid)
    view.close()


if __name__ == "__main__":
    main()
