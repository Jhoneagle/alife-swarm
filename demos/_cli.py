"""Shared CLI wiring so both demos expose the full BoidsConfig, not just n/seed.

Emergence is sensitive to the weights and radii, so make every tunable a flag
rather than a magic number the user has to edit in source.
"""
from core.config import BoidsConfig, VehicleConfig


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


def add_vehicle_args(parser):
    d = VehicleConfig()
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--n-obstacles", type=int, default=d.n_obstacles)
    parser.add_argument("--width", type=float, default=d.width)
    parser.add_argument("--height", type=float, default=d.height)
    parser.add_argument("--cruise-speed", type=float, default=d.cruise_speed)
    parser.add_argument("--light-x", type=float, default=d.light_x)
    parser.add_argument("--light-y", type=float, default=d.light_y)
    # Layer toggles drive the ablation: drop a competence and watch what breaks.
    parser.add_argument("--no-avoid", dest="enable_avoid", action="store_false")
    parser.add_argument("--no-seek", dest="enable_seek", action="store_false")
    parser.add_argument("--no-wander", dest="enable_wander", action="store_false")
    parser.set_defaults(enable_avoid=True, enable_seek=True, enable_wander=True)
    return parser


def vehicle_config_from_args(args):
    return VehicleConfig(
        seed=args.seed,
        n_obstacles=args.n_obstacles,
        width=args.width,
        height=args.height,
        cruise_speed=args.cruise_speed,
        light_x=args.light_x,
        light_y=args.light_y,
        enable_avoid=args.enable_avoid,
        enable_seek=args.enable_seek,
        enable_wander=args.enable_wander,
    )
