"""Headless M1 run: drive the subsumption vehicle with no window and emit the
M1 deliverables.

    python demos/vehicle_headless.py --seed 1 --steps 700
    python demos/vehicle_headless.py --seed 1 --ablation

Default run writes (paths relative to the repo root):
  media/vehicle_seed<seed>.gif        the vehicle navigating the obstacle field
  media/vehicle_light_seed<seed>.png  light-at-agent (goal progress) over time
  runs/<timestamp>/config.json        resolved config + seed + git commit
  runs/<timestamp>/metrics.csv        per-step light / distance / collisions

--ablation instead stitches three labeled phases into one gif (wander only ->
seek only -> full stack) so each layer's contribution is visible.
"""
import argparse
import dataclasses
import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # render offscreen, no window

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import imageio.v2 as imageio             # noqa: E402
import matplotlib                        # noqa: E402

matplotlib.use("Agg")                    # noqa: E402
import matplotlib.pyplot as plt          # noqa: E402

from _cli import add_vehicle_args, vehicle_config_from_args  # noqa: E402
from agents.vehicle import VehicleSimulation                  # noqa: E402
from core.runlog import RunLogger                             # noqa: E402
from render.vehicle_view import VehicleRenderer               # noqa: E402


def run_main(cfg, args):
    sim = VehicleSimulation(cfg)
    renderer = VehicleRenderer(cfg.width, cfg.height)
    logger = RunLogger(root=args.runs_dir).snapshot_config(cfg)
    os.makedirs(args.media_dir, exist_ok=True)

    frames, steps, lights = [], [], []
    for step in range(1, args.steps + 1):
        sim.step()
        light = sim.light_at_agent()
        steps.append(step)
        lights.append(light)
        logger.record(
            step,
            light=light,
            distance_to_light=sim.distance_to_light(),
            collisions=sim.collisions,
            layer=sim.active_layer,
        )
        if step % args.frame_every == 0:
            hud = (
                f"layer={sim.active_layer:<6} light={light:0.2f} "
                f"collisions={sim.collisions}  step={step}"
            )
            renderer.render(sim, hud=hud)
            frames.append(renderer.to_rgb_array())

    metrics_path = logger.write_metrics()

    gif_path = os.path.join(args.media_dir, f"vehicle_seed{cfg.seed}.gif")
    imageio.mimsave(gif_path, frames, fps=args.fps)

    plot_path = os.path.join(args.media_dir, f"vehicle_light_seed{cfg.seed}.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(steps, lights, color="#8ad39e")
    ax.set_xlabel("step")
    ax.set_ylabel("light at vehicle (goal progress)")
    ax.set_ylim(0, 1)
    ax.set_title(f"Light-seeking progress (seed={cfg.seed}, obstacles={cfg.n_obstacles})")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)

    print(f"gif     -> {gif_path}  ({len(frames)} frames)")
    print(f"plot    -> {plot_path}")
    print(f"run dir -> {logger.dir}")
    if metrics_path:
        print(f"metrics -> {metrics_path}")
    print(f"final light = {lights[-1]:0.3f}   collisions = {sim.collisions}")


def run_ablation(cfg, args):
    # Same world, same seed — only the enabled layers change between phases.
    phases = [
        ("wander only", dict(enable_avoid=False, enable_seek=False, enable_wander=True)),
        ("seek only (no avoid)", dict(enable_avoid=False, enable_seek=True, enable_wander=True)),
        ("full stack (avoid + seek)", dict(enable_avoid=True, enable_seek=True, enable_wander=True)),
    ]
    renderer = VehicleRenderer(cfg.width, cfg.height)
    os.makedirs(args.media_dir, exist_ok=True)

    frames = []
    for label, overrides in phases:
        phase_cfg = dataclasses.replace(cfg, **overrides)
        sim = VehicleSimulation(phase_cfg)
        collisions = 0
        for step in range(1, args.steps + 1):
            sim.step()
            collisions = sim.collisions
            if step % args.frame_every == 0:
                hud = f"{label}   light={sim.light_at_agent():0.2f}  collisions={collisions}"
                renderer.render(sim, hud=hud)
                frames.append(renderer.to_rgb_array())
        print(f"phase '{label}': final light={sim.light_at_agent():0.3f}  collisions={collisions}")

    gif_path = os.path.join(args.media_dir, f"vehicle_ablation_seed{cfg.seed}.gif")
    imageio.mimsave(gif_path, frames, fps=args.fps)
    print(f"gif     -> {gif_path}  ({len(frames)} frames)")


def main():
    parser = argparse.ArgumentParser(
        description="Headless subsumption-vehicle run with media/plot/log export (M1)"
    )
    add_vehicle_args(parser)
    parser.add_argument("--steps", type=int, default=700, help="simulation steps to run")
    parser.add_argument("--frame-every", type=int, default=2, help="capture one gif frame per N steps")
    parser.add_argument("--fps", type=int, default=30, help="gif playback frame rate")
    parser.add_argument("--ablation", action="store_true", help="stitch a layer-by-layer comparison gif")
    parser.add_argument("--media-dir", default="media")
    parser.add_argument("--runs-dir", default="runs")
    args = parser.parse_args()

    cfg = vehicle_config_from_args(args)
    if args.ablation:
        run_ablation(cfg, args)
    else:
        run_main(cfg, args)


if __name__ == "__main__":
    main()
