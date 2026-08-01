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
