"""Shared CLI wiring so both demos expose the full BoidsConfig, not just n/seed.

Emergence is sensitive to the weights and radii, so make every tunable a flag
rather than a magic number the user has to edit in source.
"""
from core.config import BoidsConfig


def add_boids_args(parser):
    d = BoidsConfig()
    parser.add_argument("--n", type=int, default=d.n)
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--width", type=float, default=d.width)
    parser.add_argument("--height", type=float, default=d.height)
    parser.add_argument("--max-speed", type=float, default=d.max_speed)
    parser.add_argument("--max-force", type=float, default=d.max_force)
    parser.add_argument("--perception-radius", type=float, default=d.perception_radius)
    parser.add_argument("--separation-radius", type=float, default=d.separation_radius)
    parser.add_argument("--weight-separation", type=float, default=d.weight_separation)
    parser.add_argument("--weight-alignment", type=float, default=d.weight_alignment)
    parser.add_argument("--weight-cohesion", type=float, default=d.weight_cohesion)
    return parser


def config_from_args(args):
    return BoidsConfig(
        n=args.n,
        seed=args.seed,
        width=args.width,
        height=args.height,
        max_speed=args.max_speed,
        max_force=args.max_force,
        perception_radius=args.perception_radius,
        separation_radius=args.separation_radius,
        weight_separation=args.weight_separation,
        weight_alignment=args.weight_alignment,
        weight_cohesion=args.weight_cohesion,
    )
