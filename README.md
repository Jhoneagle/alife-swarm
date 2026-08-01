# ALife / Swarm

Bottom-up AI in simulation — intelligence and collective behavior that *emerges*
from local rules, built up over a series of milestones (M0 Boids → M1
subsumption → M2 Lenia → M3 neuroevolution → M4 swarm/stigmergy).

**Status:** M0 Boids flocking + M1 subsumption vehicle (both runnable).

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

## Run the M1 demo (interactive)
```
python demos/vehicle_demo.py --seed 1
```
One reactive vehicle seeks a light source and dodges obstacles with **no planner
and no world model** — competence falls out of three layered reflexes
(Brooks subsumption). The vehicle is tinted by the layer currently in control:
red = *avoid* (survival, top priority), green = *seek-light* (goal),
blue = *wander* (default). Drop a layer to see what it was doing:
```
python demos/vehicle_demo.py --no-avoid    # seeks the light, but drives through obstacles
python demos/vehicle_demo.py --no-seek     # never finds the light, just wanders
```

## Export the M1 deliverables (headless)
```
python demos/vehicle_headless.py --seed 1 --steps 700
python demos/vehicle_headless.py --seed 1 --ablation
```
The first writes `media/vehicle_seed<seed>.gif`, a light-seeking progress plot
(`media/vehicle_light_seed<seed>.png`), and a `runs/<timestamp>/` snapshot with
per-step light / distance / collisions. `--ablation` stitches three labeled
phases into one gif (wander only → seek only → full stack) so each layer's
contribution is visible in a single clip.

## Test
```
pytest -q
```
Covers vector helpers, the spatial grid, ray-cast geometry, simulation
invariants (speed capped, agents stay in bounds, same seed → identical run),
M0 emergence sanity (zero weights freeze the order parameter; strong alignment
raises it), and M1 behavior (seek makes progress toward the light; the avoid
layer reduces collisions).

## Layout
```
src/core/        sim loop, config, vector + geometry helpers, spatial grid,
                 light field, run logging
src/render/      pygame views + offscreen renderers (kept separate from the sim)
src/metrics/     order parameters
src/agents/      subsumption vehicle (M1), evolved controllers (M3+)
demos/           one runnable script per milestone (+ headless exporters)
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

## Learning log — M1

*What emerged.* Goal-directed navigation with no plan: the vehicle climbs from
light ≈ 0.14 to ≈ 1.0 by ~step 320 while threading an obstacle field, purely
from three reflexes arbitrated by priority. Nothing in the agent represents the
world — it only reacts to what its sensors read *now*.

*Which parameter mattered most.* The `avoid_threshold` / `avoid_release`
hysteresis band. A single threshold makes the avoid layer chatter on an
obstacle's edge — it fires, clears by a hair, releases, re-enters — and the
vehicle jitters in place. Committing to the avoid maneuver until there is real
clearance (release > threshold) is what turns twitching into smooth detours.

*One surprise.* The ablation makes the layering undeniable. Seek-only reaches
the light just fine — and racks up ~60 collisions plowing straight through
obstacles. Add the avoid layer on top and collisions drop to zero with the light
still reached. The "intelligence" isn't in any one layer; it's in the fixed
priority that lets survival quietly override the goal.

## What's next (stretches, then M2)
- Wire `core.spatial_grid.SpatialGrid` into `BoidsSimulation.step` to scale past
  ~1000 agents (all-pairs is O(N^2)).
- M1 stretch: a "return home when energy low" layer → a tiny metabolism (the
  fitness substrate for M3).
- Then M2: continuous cellular automata (Lenia).
