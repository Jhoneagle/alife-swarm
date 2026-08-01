"""M1 demo: a subsumption vehicle seeks light and dodges obstacles, live.

    python demos/vehicle_demo.py --seed 1

The vehicle is tinted by the layer currently in control (red=avoid,
green=seek, blue=wander). Drop a layer to see its contribution, e.g.:

    python demos/vehicle_demo.py --no-avoid      # seeks light, crashes through walls
    python demos/vehicle_demo.py --no-seek       # never finds the light

`ESC` or close the window to quit.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from _cli import add_vehicle_args, vehicle_config_from_args  # noqa: E402
from agents.vehicle import VehicleSimulation                  # noqa: E402
from render.vehicle_view import VehicleView                   # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Subsumption vehicle demo (ALife/Swarm M1)")
    add_vehicle_args(parser)
    args = parser.parse_args()

    cfg = vehicle_config_from_args(args)
    sim = VehicleSimulation(cfg)
    view = VehicleView(cfg.width, cfg.height)

    step = 0
    hud = ""
    running = True
    while running:
        if view.poll_quit():
            running = False
        sim.step()
        step += 1
        if step % 5 == 0:
            hud = (
                f"layer={sim.active_layer:<6} light={sim.light_at_agent():0.2f} "
                f"collisions={sim.collisions}  step={step}  [ESC to quit]"
            )
        view.draw(sim, hud=hud)
    view.close()


if __name__ == "__main__":
    main()
