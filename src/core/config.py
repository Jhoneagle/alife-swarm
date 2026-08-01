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
