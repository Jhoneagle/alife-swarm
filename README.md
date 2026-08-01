# ALife / Swarm

Bottom-up AI in simulation — intelligence and collective behavior that *emerges*
from local rules, built up over a series of milestones (M0 Boids → M1
subsumption → M2 Lenia → M3 neuroevolution → M4 swarm/stigmergy).

**Status:** M0 — Boids flocking (runnable).

## Setup
```
python -m venv .venv
.venv\Scripts\activate         # Windows PowerShell:  .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the M0 demo (interactive)
```
python demos/boids_demo.py --n 300 --seed 1
```
- A window opens; a flock emerges within a few seconds.
- HUD shows the **alignment order parameter** (0 = disordered, 1 = perfect
  flock).
- `ESC` or close the window to quit.

Every tunable is a flag, so you can flip emergence on and off from the command
line — no editing source. For example, kill alignment and watch cohesion alone
behave differently:
```
python demos/boids_demo.py --weight-alignment 0
```
Run with `--help` to see all parameters (weights, radii, max speed/force).

## Export the deliverables (headless)
```
python demos/boids_headless.py --n 300 --seed 1 --steps 600
```
Runs the sim with no window (via the SDL dummy driver) and writes:
- `media/boids_seed<seed>.gif` — a clip of the emerging flock.
- `media/alignment_seed<seed>.png` — the alignment order parameter over time.
- `runs/<timestamp>/config.json` — the resolved config, seed, and git commit,
  so any run is reconstructable from the artifact rather than from memory.
- `runs/<timestamp>/metrics.csv` — the per-step alignment trace.

`runs/` is git-ignored (regenerable); the `media/` artifacts are committed.

## Test
```
pytest -q
```
Covers vector helpers, the spatial grid, simulation invariants (speed capped,
agents stay in bounds, same seed → identical run), and emergence sanity (zero
weights freeze the order parameter; strong alignment raises it).

## Layout
```
src/core/        sim loop, config, vector helpers, spatial grid, run logging
src/render/      pygame view + offscreen renderer (kept separate from the sim)
src/metrics/     order parameters
src/agents/      (M1+) subsumption / evolved controllers
demos/           one runnable script per milestone (+ a headless exporter)
tests/           invariant + helper tests
media/           exported gifs / plots
runs/            per-run config + metric traces (git-ignored)
```

## Learning log — M0

*What emerged.* From random headings (alignment order ≈ 0.09) a coherent flock
self-organizes purely from the three local rules: the order parameter climbs to
≈ 0.95 by roughly step 150 and then holds — no agent ever sees the whole flock.

*Which parameter mattered most.* `perception_radius`. It sets how many neighbors
each agent averages over, so it gates whether local agreement can percolate into
global order at all: too small and the flock fragments into independent clusters
that never phase-lock; widen it and the alignment curve both rises sooner and
settles higher.

*One surprise.* Separation is what keeps the flock *alive*-looking rather than
collapsing. With separation weak, cohesion wins and everything condenses into a
single dense blob whose alignment reads high but whose motion is dead. The
compelling, restless flock lives in a narrow band where separation and cohesion
are near balance — emergence is a tuning, not a switch.

## What's next (M0 stretch, then M1)
- Wire `core.spatial_grid.SpatialGrid` into `BoidsSimulation.step` to scale past
  ~1000 agents (all-pairs is O(N^2)).
- Add sliders for live parameter tuning.
- Then M1: a Braitenberg / subsumption vehicle.
