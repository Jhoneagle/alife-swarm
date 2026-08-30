# ALife / Swarm

Bottom-up AI in simulation — intelligence and collective behavior that *emerges*
from local rules, built up over a series of milestones (M0 Boids → M1
subsumption → M2 Lenia → M3 neuroevolution → M4 swarm/stigmergy).

**Status:** M0 Boids → M1 subsumption → M2 Lenia → M3 NEAT foraging → M4
stigmergic swarm → M5 MAP-Elites quality-diversity → M6 evolved morphology → M7
web export — all seven milestones runnable.

## Gallery

A visual tour of every milestone — or open the standalone
[**project page**](docs/index.html), or play the
[**in-browser Boids**](#interactive--web-export-m7) below.

<table>
<tr>
<td align="center"><b>M0</b> Boids flocking<br><img src="media/boids_seed1.gif" width="360"></td>
<td align="center"><b>M1</b> Subsumption vehicle<br><img src="media/vehicle_seed1.gif" width="360"></td>
</tr>
<tr>
<td align="center"><b>M2</b> Lenia continuous CA<br><img src="media/lenia_seed1.gif" width="360"></td>
<td align="center"><b>M3</b> NEAT-evolved foraging<br><img src="media/forage_seed0.gif" width="360"></td>
</tr>
<tr>
<td align="center"><b>M4</b> Stigmergic swarm<br><img src="media/swarm_seed1.gif" width="360"></td>
<td align="center"><b>M6</b> Evolved creature<br><img src="media/creature_seed0.gif" width="360"></td>
</tr>
<tr>
<td align="center"><b>M5</b> MAP-Elites archive<br><img src="media/qd_archive_seed0.png" width="360"></td>
<td align="center">every clip + plot on the<br><a href="docs/index.html">project page →</a></td>
</tr>
</table>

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

## Run the M3 demo (interactive)
```
python demos/forage_demo.py
```
A neural controller forages live — the triangle eats the glowing pellets with
**no hand-coded behavior**. Its weights *and its wiring* were discovered by a
hand-rolled NEAT (NeuroEvolution of Augmenting Topologies): genomes start as a
bare sensor→motor layer and *complexify*, mutation adding connections and
splitting them into hidden nodes, while speciation protects a new structure long
enough to be optimised. The demo loads the champion in
`media/forage_champion.json` (written by the headless run) if present, otherwise
it evolves one first (progress prints to the console). Force a fresh run with
`--evolve`, or shorten it with `--generations 15`. `ESC` or close to quit.

## Export the M3 deliverables (headless)
```
python demos/forage_headless.py --seed 0
```
Evolves a foraging controller with no window and writes:
- `media/forage_seed<seed>.gif` — the evolved champion foraging on an unseen map.
- `media/forage_fitness_seed<seed>.png` — best + population-mean fitness per generation.
- `media/forage_network_seed<seed>.png` — the champion's evolved network topology.
- `media/forage_champion.json` — the champion genome (the demo replays it).
- `runs/<timestamp>/` — resolved config + per-generation best / mean / species count.

Fitness is pellets eaten (the *outcome*), never a "move toward food" shaping term
— so navigation is discovered, not handed over. Each genome is scored on several
seeded layouts and averaged, so it can't win by overfitting one lucky map. The
champion is rendered on the base `--seed` layout, which is *not* one of the
evaluation seeds — an honestly unseen map.

## Run the M4 demo (interactive)
```
python demos/swarm_demo.py
```
An ant swarm forages between the blue **nest** and the green **food**, live —
**no ant knows the route**. Each ant follows two local rules: lay a pheromone,
and steer up the *other* pheromone's gradient. A reinforcing trail self-organises
in the shared field (warm wash = home trail, green = food trail; ants turn yellow
while carrying), and the colony's delivered count climbs. Coordination lives in
the environment (stigmergy), not in any ant. Kill it to see it was the trail all
along:
```
python demos/swarm_demo.py --no-pheromone    # ants ignore the field -> random search
```
`ESC` or close the window to quit.

## Export the M4 deliverables (headless)
```
python demos/swarm_headless.py --seed 1
```
Runs the swarm with no window and writes:
- `media/swarm_seed<seed>.gif` — the pheromone trail self-organising between nest and food.
- `media/swarm_delivered_seed<seed>.png` — food delivered over time, stigmergy vs a
  random-search control on the *same* layout (the collective gain is the gap).
- `runs/<timestamp>/` — resolved config + per-step delivered / carrying / trail strength.

The order parameter is cumulative food delivered: it stays flat while ants search
blind, then its slope jumps the moment the trail connects nest to food — emergence
you can point to on the curve.

## Run the M5 demo (interactive)
```
python demos/qd_demo.py
```
Replays a handful of behaviourally distinct **elites** from a MAP-Elites archive,
one after another, so you can *see* what quality-diversity buys: the same forage
task solved in visibly different styles (fittest / fast & straight / wiggly /
slow). It loads `media/qd_showcase.json` (written by the headless run) if present,
otherwise it illuminates a quick archive first. `--evolve` forces a fresh run.
`ESC` or close the window to quit.

## Export the M5 deliverables (headless)
```
python demos/qd_headless.py --seed 0
```
Runs **MAP-Elites** (quality-diversity) and an **objective-only** baseline on the
*same* M3 forage task and evaluation budget, then writes:
- `media/qd_archive_seed<seed>.png` — the illuminated archive: the best forager in
  each cell of a 2D behaviour space (x = mean speed, y = path wiggliness), coloured
  by pellets eaten.
- `media/qd_compare_seed<seed>.png` — behaviour coverage and best fitness vs
  evaluations, MAP-Elites vs objective.
- `media/qd_showcase.json` — a few distinct elites (the demo replays them).
- `runs/<timestamp>/` — resolved config + per-checkpoint coverage / best / qd-score.

Same peak fitness for the same budget, but MAP-Elites keeps the best solution of
*every* behaviour while objective search collapses onto one — the coverage gap is
the whole point.

## Run the M6 demo (interactive)
```
python demos/creature_demo.py
```
Watch an **evolved creature** locomote — a body of point masses and springs whose
*shape* and whose *muscles* were both discovered by evolution, selected only for
distance travelled. Nothing about the gait is hand-coded: orange springs are
muscles, grey ones struts, and the camera follows the creature as the ground ticks
scroll past. Loads `media/creature_champion.json` (written by the headless run) if
present, otherwise evolves one first. `--evolve` forces a fresh run. `ESC` or close
to quit.

## Export the M6 deliverables (headless)
```
python demos/creature_headless.py --seed 0
```
Evolves creatures with no window (a GA co-evolving body plan + muscle controller)
and writes:
- `media/creature_seed<seed>.gif` — the champion creature locomoting.
- `media/creature_gallery_seed<seed>.png` — several distinct evolved body plans,
  settled on the ground (their real functional form).
- `media/creature_fitness_seed<seed>.png` — best + mean distance over generations.
- `media/creature_champion.json` — the champion genome (the demo replays it).
- `runs/<timestamp>/` — resolved config + per-generation best / mean distance.

The order parameter is distance locomoted. The physics is hand-rolled mass-spring
(no engine): muscles drive spring rest-lengths with a sine wave, and ground
friction is what turns that oscillation into forward motion.

## Interactive / web export (M7)

The whole point of these sims is that they're worth *showing*, so the deliverables
are packaged two ways.

**A shareable project page** — [`docs/index.html`](docs/index.html) is a single
self-contained page (no CDN, no build) embedding every milestone's clip and plot
with its "what emerged" caption. Open it locally, or serve it with GitHub Pages
from the repo root and the `../media/` links resolve.

**A live in-browser demo** — the Boids demo is packaged for the web with
[pygbag](https://pypi.org/project/pygbag/) (pygame → WebAssembly). It runs the
same three local rules, with the rule weights on the keyboard so you can flip
emergence on and off in the browser (set alignment to 0 and watch the flock
dissolve):
```
pip install pygbag
pygbag web/main.py        # opens a localhost URL; also writes web/build/web/ to host
```
`web/main.py` is a self-contained async mirror of the desktop Boids (pygame +
numpy only), so the WASM bundle has no dependency on the `src/` layout.

## Test
```
pytest -q
```
Covers vector helpers, the spatial grid, ray-cast geometry, simulation
invariants (speed capped, agents stay in bounds, same seed → identical run),
M0 emergence sanity (zero weights freeze the order parameter; strong alignment
raises it), M1 behavior (seek makes progress toward the light; the avoid layer
reduces collisions), and M2 Lenia (kernel normalized, state stays clipped,
alive params stay bounded and non-zero, narrow growth dies), and M3 NEAT
(minimal genome fully connected; network forward pass matches a hand computation;
add-node splits a connection; crossover yields a runnable child; compatibility
distance grows with weight divergence; evolution is deterministic per seed and
elitism keeps the best monotonic; the forage task stays in bounds and a
gradient-following controller out-eats a null one), and M4 swarm (pheromone
evaporates and diffuses to its neighbours, the field stays capped, ants stay in
bounds, runs are deterministic per seed, and stigmergy out-forages a random-search
control), and M5 quality-diversity (behaviour descriptors stay bounded and
deterministic, the archive keeps the best genome per cell, and MAP-Elites
illuminates far more of the behaviour space than objective-only search on the same
budget), and M6 morphology (random bodies are connected and actuated, mutation
preserves those invariants, the physics stays finite and above ground, evolution
improves distance and is deterministic per seed, and with friction switched off
locomotion is provably impossible), and M7 web export (the project page has no
broken media links, and the standalone web Boids flocks and its alignment toggle
works).

## Layout
```
src/core/        sim loop, config, vector + geometry helpers, spatial grid,
                 light field, run logging
src/ca/          Lenia continuous cellular automaton (M2)
src/evo/         hand-rolled NEAT — genome, network, speciation, fitness (M3);
                 MAP-Elites quality-diversity (M5, evo/qd.py)
src/swarm/       stigmergic ant swarm — pheromone field + vectorized ants (M4)
src/creatures/   evolved morphology — mass-spring physics, body-plan genome, GA (M6)
src/render/      pygame views + offscreen renderers (kept separate from the sim)
src/metrics/     order parameters (flock alignment, field mass)
src/agents/      subsumption vehicle (M1), forage task for evolved controllers (M3)
demos/           one runnable script per milestone (+ headless exporters)
tests/           invariant + helper tests
web/             pygbag-ready interactive Boids — pygame → WebAssembly (M7)
docs/            standalone project-page gallery, index.html (M7)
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

## Learning log — M3

*What emerged.* Goal-directed foraging with nothing hand-coded: a controller
whose weights *and* wiring were both evolved, selected only on pellets eaten.
Over 40 generations the best genome climbs from ≈ 1.75 to 4.0 pellets while the
population self-organises into ≈ 11 species — no rule in the agent says "go to
food", yet the behaviour appears.

*Which parameter mattered most.* `compat_threshold` — the speciation knob. Set
too high, the whole population collapses into a single species, everything
competes directly, and the mean fitness stagnates around 0.7. Drop it so ten-odd
species coexist and fitness sharing shields each new structure, and the
population mean nearly doubles: the gain came from *protecting diversity*, not
from any weight- or crossover-rate tuning. Speciation is the load-bearing idea in
NEAT, and you can watch it do the work by turning it off.

*One surprise.* The champion barely uses its brain. It evolved a single hidden
node and left two of its three distance rays disconnected entirely — the simplest
wiring that climbs the food gradient was enough to win, and NEAT's structural
complexity mostly accumulated in the *population*, not the winner. A reminder that
selection optimises the outcome, not elegance: if a near-linear reflex forages
well, that is what survives.

## Learning log — M4

*What emerged.* A foraging trail no ant represents. Delivery stays near zero
while the swarm searches blind, then the moment a returning ant lays a food trail
that reaches the nest, searchers lock onto it and the colony's delivery rate
jumps — ≈ 3× a random-search control (192 vs 64 pellets over 1500 steps on the
same layout). The route lives in the shared pheromone field, not in any ant's
head.

*Which parameter mattered most.* The pheromone rates — above all the deposit
*decay*. A constant deposit quietly breaks everything: searching ants mark "home"
across the whole arena, so the home field peaks wherever ants crowd (near the
food), and carriers climbing it get dragged the wrong way — the swarm found food
but never returned (0 delivered). Fading each ant's deposit since it last touched
its source concentrates "home" at the nest and "food" at the food, so the two
gradients finally point where they should. Evaporation is the other half: without
it a stale trail never fades and the colony can't re-route.

*One surprise.* The trail *hurts before it helps* — for a few hundred steps the
pheromone swarm delivers *less* than random search, because a half-formed trail
lures searchers off open exploration onto a path that doesn't yet reach food; the
payoff only lands once the trail connects end to end (that's the elbow in the
plot). And pure stigmergy couldn't reliably bring ants home at all: real ants
path-integrate a home vector rather than trust the trail to return, and adding
that innate homeward pull is what turned a deadlocking swarm into a working
colony. The pheromone *optimises* the route; it doesn't *find* it.

## Learning log — M5

*What emerged.* An illuminated map of foraging behaviours. Reusing the exact M3
genome, mutation and forage task, MAP-Elites keeps the best forager in each cell
of a 2D behaviour space (mean speed × path wiggliness) and fills ≈ 72% of it,
while an objective-only baseline on the *same* budget collapses to under 1%
coverage — both reaching the *same* peak fitness (3.5 pellets). One run returns
hundreds of distinct working controllers instead of one champion.

*Which parameter mattered most.* The behaviour descriptor itself — the choice of
what counts as "different". Fitness never enters selection in MAP-Elites; a genome
is kept only for being the best *in its cell*, so the descriptor axes are what the
search actually explores. Pick axes the task doesn't care about and you illuminate
a pretty but useless map; pick speed and wiggliness and the archive lays bare that
good foraging lives in one corner (fast and straight) while every other style is
still catalogued. The descriptor is the experiment.

*One surprise.* Diversity was nearly free. The intuition is that spreading effort
across the whole behaviour space must cost you peak fitness — but MAP-Elites
matched the objective run's best forager while also keeping ~290 others. The
objective run is even a hair *faster* to the peak early on (pure exploitation),
yet it throws away everything it passed through; MAP-Elites pays a negligible
fitness tax for a whole atlas of solutions. "The objective is the enemy of the
objective" is easy to say and startling to watch on the coverage plot.

## Learning log — M6

*What emerged.* Locomotion with no hand-coded gait, and no fixed body. A GA
co-evolving a creature's *skeleton* (nodes and springs) with its *muscles*
(per-spring oscillators) found creatures that crawl: best distance climbs from
≈ 140 to ≈ 900 over 40 generations, and the same open-loop sine wave becomes a
different gait on a different body — the body is doing part of the control
("morphological computation").

*Which parameter mattered most.* Friction, and not by a little — by everything.
A creature's muscles are *internal* forces, and internal forces can't move a
body's centre of mass; only an external horizontal force can, and the only one in
this world is ground friction. Set it to zero and the centre of mass provably
cannot advance — distance drops to exactly zero for every creature, however
frantically it flails. The whole milestone rests on the one contact term that
lets a gait *bite*.

*One surprise.* The simplest bodies won. Pure-distance selection favoured a
spindly four-node lever-arm crawler — a raised oscillating limb that swings and
drags a small ground cluster forward — over the more elaborate six- and eight-node
bodies in the same population. Complexity was never rewarded, so it never took
hold; to get Karl-Sims-style many-limbed creatures you have to select for
something beyond raw distance (or charge a cost for simplicity). Morphological
computation cuts both ways: if the body can do the work, a very simple body will.

## Learning log — M7

*What emerged.* Reach, not a new behaviour. The six sims were already research
artifacts; M7 turns them into things someone can *see* without a Python
environment — a single self-contained `docs/index.html` gallery, and the Boids
demo compiled to WebAssembly so it runs live in a browser tab.

*Which parameter mattered most.* The async yield. pygbag can't just run a
`while True` render loop — the browser's own event loop has to breathe, so the
frame loop must be `async` and `await asyncio.sleep(0)` once per frame. That one
line is the whole difference between a page that renders and a tab that hangs; the
rest of the sim is unchanged.

*One surprise.* The headless-first discipline from M0 paid off one last time. The
sim was already decoupled from rendering and free of blocking I/O, so the port was
almost entirely additive — a self-contained async entry point, no rewrite. The
architecture decision made for *evolution speed* (run `sim.step()` with no window)
turned out to be exactly what a browser needs too.

## What's next (the roadmap is done — these are open threads)
- Wire `core.spatial_grid.SpatialGrid` into `BoidsSimulation.step` to scale past
  ~1000 agents (all-pairs is O(N^2)).
- M1 stretch: a "return home when energy low" layer → a tiny metabolism.
- M2 stretch: a hand-designed orbium seed (a *moving* glider), and an
  auto-explorer that mutates parameters and keeps runs whose mass stays bounded
  and non-constant — a literal search for life.
- M3 stretches: a survival task with the M1 metabolism (a depleting energy
  budget) so fitness rewards staying alive; co-evolved predators and prey; and
  parallelising genome evaluation (episodes are embarrassingly parallel).
- M4 stretches: several food sources (watch division of labour and trail
  competition emerge); measure collective efficiency vs ant count — does it scale
  super-linearly? — and evolve the ant's pheromone rates instead of tuning them.
- M5 stretches: pure novelty search (select on behavioural distance alone, no
  fitness) alongside MAP-Elites; a richer behaviour descriptor; CVT-MAP-Elites for
  higher-dimensional descriptors.
- M6 stretches: reward something beyond raw distance (efficiency, or a cost on
  nodes) to pressure richer body plans; give muscles a closed-loop controller
  (sense ground contact / body angle) instead of open-loop oscillators; run
  MAP-Elites over morphology (illuminate body-shape space).
- M7 stretches: package M2 Lenia and M4 swarm for the web too (not just Boids);
  host the pygbag build on GitHub Pages; add real HTML sliders over the WASM
  canvas; mp4 gallery via the `imageio-ffmpeg` extra.
