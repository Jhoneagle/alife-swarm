# ALife / Swarm

Bottom-up AI in simulation — intelligence and collective behavior that *emerges*
from local rules, built up over a series of milestones (M0 Boids → M1
subsumption → M2 Lenia → M3 neuroevolution → M4 swarm/stigmergy).

**Status:** M0 Boids flocking + M1 subsumption vehicle + M2 Lenia CA (all runnable).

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

## Run the M2 demo (interactive)
```
python demos/lenia_demo.py --seed 1
```
Lenia is Conway's Life generalized to continuous state, space, and time: a
real-valued grid updated by `A ← clip(A + dt·G(K*A), 0, 1)`, where `K*` is a
ring-kernel convolution on a torus and `G` is a smooth growth function. A random
soup self-organizes into a lattice of ring-shaped structures. The growth window
is the life/death knob:
```
python demos/lenia_demo.py --growth-sigma 0.012    # too narrow -> the field dies
python demos/lenia_demo.py --growth-sigma 0.028    # alive (default)
```
The convolution is the hot path: because the world is a torus, `K*A` is a
*circular* convolution, so we precompute the kernel's FFT once (`numpy.fft`) and
reuse it every step — no scipy needed.

## Export the M2 deliverables (headless)
```
python demos/lenia_headless.py --seed 1 --steps 400
```
Writes `media/lenia_seed<seed>.gif`, a mass-over-time plot
(`media/lenia_mass_seed<seed>.png`, mass = Σ cells is the order parameter), and
a `runs/<timestamp>/` snapshot.

## Test
```
pytest -q
```
Covers vector helpers, the spatial grid, ray-cast geometry, simulation
invariants (speed capped, agents stay in bounds, same seed → identical run),
M0 emergence sanity (zero weights freeze the order parameter; strong alignment
raises it), M1 behavior (seek makes progress toward the light; the avoid layer
reduces collisions), and M2 Lenia (kernel normalized, state stays clipped,
alive params stay bounded and non-zero, narrow growth dies).

## Layout
```
src/core/        sim loop, config, vector + geometry helpers, spatial grid,
                 light field, run logging
src/ca/          Lenia continuous cellular automaton (M2)
src/render/      pygame views + offscreen renderers (kept separate from the sim)
src/metrics/     order parameters (flock alignment, field mass)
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

## Learning log — M2

*What emerged.* From a random soup, one local convolution rule self-organizes a
whole lattice of ring-shaped cell-like structures — order with no seed pattern
and no design. Total mass climbs from a few hundred to a bounded plateau
(≈ 3400 cells on a 128² grid) and holds: the field is neither dead nor
saturated.

*Which parameter mattered most.* The growth window `growth_sigma`, together with
the initial density. It is a knife-edge between three regimes: too narrow a
window (σ ≲ 0.017), or a soup whose mean sits far from `growth_mu`, and every
cell's growth goes negative and the field dies to zero; a mid window
(σ ≈ 0.024–0.030) gives the stable self-organized lattice; a wide window
(σ ≈ 0.06) packs the grid with smaller, busier rings whose mass never fully
settles. Most of the parameter space is dead — the "start from a known point and
perturb" advice is not optional.

*One surprise.* The naive default kills it. A uniform soup at density 1.0 has a
local mean near 0.5, but growth peaks at μ = 0.15 — so the very first step drives
every cell's growth strongly negative and the whole field collapses in a few
dozen steps. Life needed the *initial density* dropped to ~0.5 so the soup's
local averages land inside the narrow growth window. The lesson is pure Lenia:
the rule and the initial condition have to be tuned together, not separately.

## What's next (stretches, then M3)
- Wire `core.spatial_grid.SpatialGrid` into `BoidsSimulation.step` to scale past
  ~1000 agents (all-pairs is O(N^2)).
- M1 stretch: a "return home when energy low" layer → a tiny metabolism (the
  fitness substrate for M3).
- M2 stretch: a hand-designed orbium seed (a *moving* glider), and an
  auto-explorer that mutates parameters and keeps runs whose mass stays bounded
  and non-constant — a literal search for life.
- Then M3: neuroevolution (NEAT) — evolved controllers.
