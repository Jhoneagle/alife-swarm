"""Tunable parameters for the Boids simulation.

Emergence is sensitive to these — the demo exposes them so you can feel how
small changes flip the flock between order and chaos.
"""
from dataclasses import dataclass


@dataclass
class BoidsConfig:
    n: int = 200
    width: float = 1000.0
    height: float = 700.0
    dt: float = 1.0
    max_speed: float = 4.0
    max_force: float = 0.15
    perception_radius: float = 60.0
    separation_radius: float = 25.0
    weight_separation: float = 1.6
    weight_alignment: float = 1.0
    weight_cohesion: float = 1.0
    seed: int = 0


@dataclass
class VehicleConfig:
    """M1 subsumption vehicle: one reactive agent, layered competences.

    Every tunable lives here so the demo can flip layers on/off and reshape the
    world without editing source.
    """
    # world
    width: float = 900.0
    height: float = 600.0
    seed: int = 0
    # light source (the goal the seek layer chases)
    light_x: float = 820.0
    light_y: float = 300.0
    light_scale: float = 300.0          # falloff distance of the radial light field
    # obstacles: seeded random circles
    n_obstacles: int = 7
    obstacle_min_radius: float = 25.0
    obstacle_max_radius: float = 55.0
    # vehicle body / motion
    start_x: float = 80.0
    start_y: float = 300.0
    start_heading: float = 0.0
    vehicle_radius: float = 10.0
    cruise_speed: float = 2.4
    max_turn: float = 0.22              # rad per step, hard cap on turn rate
    # light sensors (the Braitenberg pair)
    light_sensor_angle: float = 0.6     # half-separation of the two light sensors
    light_sensor_offset: float = 16.0   # how far ahead of the body they sit
    seek_gain: float = 3.0
    seek_threshold: float = 0.02        # min light before the seek layer bothers
    # distance rays (feed the avoid layer)
    ray_spread: float = 0.5             # angle of the two side rays off heading
    ray_max_dist: float = 150.0
    avoid_threshold: float = 55.0       # start avoiding below this clearance
    avoid_release: float = 90.0         # stop avoiding above this (hysteresis band)
    avoid_turn: float = 0.22
    avoid_speed: float = 1.3
    sensor_lowpass: float = 0.5         # EMA on ray distances (1 = no smoothing)
    # wander (the default activity)
    wander_turn: float = 0.15
    # layer toggles — for the ablation clip
    enable_avoid: bool = True
    enable_seek: bool = True
    enable_wander: bool = True


@dataclass
class ForageConfig:
    """M3 foraging task: the headless episode a NEAT-evolved controller is scored on.

    One agent, sensors in / motors out, eats food pellets it touches. Fitness is
    the *outcome* (pellets eaten in a fixed horizon), never the method — so the
    controller has to discover navigation, not be handed it. Pellets respawn at
    random free spots when eaten, so a good genome must keep travelling rather
    than camp one cluster (the classic reward-hack this task guards against).
    """
    # world
    width: float = 720.0
    height: float = 540.0
    seed: int = 0
    n_obstacles: int = 4
    obstacle_min_radius: float = 30.0
    obstacle_max_radius: float = 55.0
    # food
    n_food: int = 8                     # pellets present at once
    food_radius: float = 10.0           # eaten within agent_radius + this
    food_scale: float = 140.0           # falloff of the food-intensity the nose senses
    # agent body / motion
    agent_radius: float = 9.0
    max_speed: float = 4.0
    min_speed: float = 0.4              # a throttle floor so a dead net still drifts (and gets scored)
    max_turn: float = 0.30             # rad per step, hard cap
    # sensors
    nose_angle: float = 0.5            # half-separation of the two food-sense points
    nose_offset: float = 14.0          # how far ahead of the body they sit
    ray_spread: float = 0.6            # angle of the two side clearance rays off heading
    ray_max_dist: float = 160.0
    # episode
    episode_steps: int = 450


@dataclass
class NeatConfig:
    """M3 hand-rolled NEAT: the evolutionary knobs, kept separate from the task.

    Minimal NeuroEvolution of Augmenting Topologies — genomes start as a direct
    sensor->motor layer and *complexify*: mutations add connections and split
    them into hidden nodes, so the wiring itself evolves, not just the weights.
    Speciation (compatibility distance + fitness sharing) protects a new
    structural innovation long enough to be optimised before it must compete.
    """
    pop_size: int = 100
    generations: int = 40
    seed: int = 0
    eval_seeds: int = 4                 # episodes per genome, averaged — don't overfit one layout
    # mutation rates
    weight_mutate_prob: float = 0.8     # chance to perturb the weights of a genome
    weight_perturb_prob: float = 0.9    # per-connection: nudge (else fully reassign)
    weight_perturb_scale: float = 0.4
    add_conn_prob: float = 0.06
    add_node_prob: float = 0.05
    # compatibility distance
    c_excess: float = 1.0
    c_disjoint: float = 1.0
    c_weight: float = 0.5
    compat_threshold: float = 1.0       # weight-dominated for these small nets; ~1.0 gives a handful of species
    # reproduction
    survival_frac: float = 0.4          # top fraction of a species that may breed
    elitism: int = 1                    # champions carried to the next gen unchanged
    crossover_prob: float = 0.75        # else offspring is a mutated clone of one parent


@dataclass
class LeniaConfig:
    """M2 continuous cellular automaton (Lenia).

    A ← clip(A + dt · G(K * A), 0, 1), on a torus. Emergence is razor-sensitive
    to growth_mu / growth_sigma / kernel_radius — most of this space is dead, so
    defaults sit on a known-alive point and the demo perturbs from there.
    """
    height: int = 128
    width: int = 128
    kernel_radius: int = 13
    growth_mu: float = 0.15
    growth_sigma: float = 0.028  # known-alive: soup self-organizes into a ring lattice
    dt: float = 0.1
    seed: int = 0
    init: str = "random"        # "random" soup | "gaussian" single bump
    init_patch: float = 0.30    # random soup fills this fraction of the grid
    init_density: float = 0.5   # scale on the random cell values


@dataclass
class CreatureConfig:
    """M6 evolved morphology: co-evolve a 2D creature's *body* and its *brain*.

    A creature is point masses linked by springs; some springs are muscles whose
    rest length oscillates. A GA mutates the body plan (nodes, springs, which are
    muscles) AND the controller (per-muscle amplitude/phase, global gait frequency)
    together, selecting for distance locomoted. The body does part of the control
    ('morphological computation') — the same oscillator produces a different gait
    on a different skeleton. Hand-rolled mass-spring physics, no physics engine.
    """
    seed: int = 0
    # physics (semi-implicit Euler; params chosen for stability at this dt)
    dt: float = 0.05
    gravity: float = 6.0
    stiffness: float = 60.0
    spring_damping: float = 3.0        # damps oscillation along each spring (stops blow-up)
    air_damping: float = 0.008         # global velocity bleed
    friction: float = 0.35             # horizontal velocity lost per step on ground contact
    mass: float = 1.0
    start_height: float = 8.0          # drop height above the ground
    # muscles
    amp_max: float = 0.35              # max fractional rest-length oscillation
    freq_min: float = 0.03
    freq_max: float = 0.18
    # body initialisation
    init_nodes_min: int = 4
    init_nodes_max: int = 7
    node_spread: float = 14.0          # half-width of the initial node cloud
    extra_spring_frac: float = 0.4     # springs beyond the spanning tree
    muscle_prob: float = 0.5
    # episode
    settle_steps: int = 40             # drop + settle before distance is measured
    episode_steps: int = 600
    # GA
    pop_size: int = 64
    generations: int = 40
    elitism: int = 2
    survival_frac: float = 0.4
    # mutation rates
    node_jitter_prob: float = 0.6
    node_jitter_scale: float = 2.5
    add_node_prob: float = 0.12
    remove_node_prob: float = 0.10
    add_spring_prob: float = 0.15
    remove_spring_prob: float = 0.12
    toggle_muscle_prob: float = 0.20
    muscle_perturb_prob: float = 0.7
    muscle_perturb_scale: float = 0.15
    freq_perturb_prob: float = 0.30
    freq_perturb_scale: float = 0.03


@dataclass
class QdConfig:
    """M5 quality-diversity (MAP-Elites): illuminate the *behaviour space* of
    foraging controllers instead of chasing a single champion. Reuses the M3 NEAT
    genome and the forage task unchanged — only the *selection* differs: keep the
    best genome in each behaviour cell, not the best genome overall.

    Behaviour descriptor (the 2D grid axes), both in [0, 1] per episode:
      bd1 — mean throttle: how fast the agent tends to move (slow ↔ flat-out).
      bd2 — mean turn magnitude: how straight vs wiggly its path is.
    Fitness (what colours a filled cell) stays pellets eaten. Mutation rates,
    eval-seed count and the forage task come from NeatConfig / ForageConfig.
    """
    resolution: int = 20        # archive is resolution x resolution behaviour cells
    n_init: int = 200           # random genomes seeded before illumination begins
    iterations: int = 1600      # variation steps (each one evaluation) after init
    objective_pop: int = 40     # population size of the objective-search baseline
    checkpoint_every: int = 100  # how often to record a coverage/best-fitness point
    seed: int = 0


@dataclass
class SwarmConfig:
    """M4 stigmergic swarm: ants foraging between a nest and food via pheromone.

    No agent knows the route. Each ant follows two local rules — deposit a
    pheromone, and steer up the *other* pheromone's gradient — and a shortest-path
    trail self-organises in the shared field between nest and food. Coordination
    lives in the environment (stigmergy), not in any ant. The pheromone rates
    (deposit / evaporation / diffusion) dominate the behaviour, so they're exposed:
    without evaporation a trail can never forget a stale path.
    """
    # world
    width: float = 720.0
    height: float = 500.0
    seed: int = 0
    n_ants: int = 140
    nest_x: float = 110.0
    nest_y: float = 250.0
    nest_radius: float = 28.0
    food_x: float = 610.0
    food_y: float = 250.0
    food_radius: float = 34.0
    # ant motion
    speed: float = 2.2
    max_turn: float = 0.38              # rad per step toward the sensed gradient
    homing_gain: float = 0.18          # carriers path-integrate home (an innate home vector);
                                       # the pheromone only sharpens the route, doesn't find it
    wander: float = 0.14               # random heading jitter each step
    sensor_dist: float = 13.0          # how far ahead the three pheromone sensors sample
    sensor_angle: float = 0.55         # half-separation of the side sensors
    # pheromone field
    cell: float = 5.0                  # world px per grid cell
    deposit: float = 6.0               # pheromone laid per ant per step (at full strength)
    deposit_decay: float = 0.985       # deposit strength fades since leaving the source, so
                                       # 'home' peaks at the nest and 'food' at the food — the
                                       # mechanism that orients the two gradients correctly
    evaporation: float = 0.015         # fraction the field loses each step (forgetting)
    diffusion: float = 0.12            # fraction blended with 4-neighbours each step (spreading)
    field_max: float = 90.0            # cap so trails stay bounded and render cleanly
    # ablation toggles — turn stigmergy off to prove the trails are what forage
    enable_pheromone: bool = True      # False: ants ignore the field (pure random search)
    enable_deposit: bool = True
    # episode
    episode_steps: int = 1500
