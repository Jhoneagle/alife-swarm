"""Shared CLI wiring so both demos expose the full BoidsConfig, not just n/seed.

Emergence is sensitive to the weights and radii, so make every tunable a flag
rather than a magic number the user has to edit in source.
"""
from core.config import (
    BoidsConfig,
    CreatureConfig,
    ForageConfig,
    LeniaConfig,
    NeatConfig,
    QdConfig,
    SwarmConfig,
    VehicleConfig,
)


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


def add_forage_args(parser):
    """M3: the foraging task + the NEAT knobs. One --seed drives both the world
    layouts and the evolutionary RNG so a whole run reproduces from it."""
    fd = ForageConfig()
    nd = NeatConfig()
    parser.add_argument("--seed", type=int, default=fd.seed)
    parser.add_argument("--width", type=float, default=fd.width)
    parser.add_argument("--height", type=float, default=fd.height)
    parser.add_argument("--n-obstacles", type=int, default=fd.n_obstacles)
    parser.add_argument("--n-food", type=int, default=fd.n_food)
    parser.add_argument("--episode-steps", type=int, default=fd.episode_steps)
    parser.add_argument("--pop-size", type=int, default=nd.pop_size)
    parser.add_argument("--generations", type=int, default=nd.generations)
    parser.add_argument("--eval-seeds", type=int, default=nd.eval_seeds)
    parser.add_argument("--compat-threshold", type=float, default=nd.compat_threshold)
    return parser


def forage_config_from_args(args):
    return ForageConfig(
        seed=args.seed,
        width=args.width,
        height=args.height,
        n_obstacles=args.n_obstacles,
        n_food=args.n_food,
        episode_steps=args.episode_steps,
    )


def neat_config_from_args(args):
    return NeatConfig(
        seed=args.seed,
        pop_size=args.pop_size,
        generations=args.generations,
        eval_seeds=args.eval_seeds,
        compat_threshold=args.compat_threshold,
    )


def add_creature_args(parser):
    """M6: evolve creature morphology + controller. One --seed drives the whole run."""
    d = CreatureConfig()
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--pop-size", type=int, default=d.pop_size)
    parser.add_argument("--generations", type=int, default=d.generations)
    parser.add_argument("--episode-steps", type=int, default=d.episode_steps)
    parser.add_argument("--friction", type=float, default=d.friction)
    parser.add_argument("--gravity", type=float, default=d.gravity)
    return parser


def creature_config_from_args(args):
    return CreatureConfig(
        seed=args.seed,
        pop_size=args.pop_size,
        generations=args.generations,
        episode_steps=args.episode_steps,
        friction=args.friction,
        gravity=args.gravity,
    )


def add_qd_args(parser):
    """M5: MAP-Elites over the M3 forage task. One --seed drives the layouts and
    the QD RNG. Reuses the forage horizon and NEAT eval-seed count."""
    qd = QdConfig()
    parser.add_argument("--seed", type=int, default=qd.seed)
    parser.add_argument("--episode-steps", type=int, default=400)
    parser.add_argument("--eval-seeds", type=int, default=2)   # 2 is plenty for illumination
    parser.add_argument("--resolution", type=int, default=qd.resolution)
    parser.add_argument("--n-init", type=int, default=qd.n_init)
    parser.add_argument("--iterations", type=int, default=qd.iterations)
    return parser


def qd_forage_config_from_args(args):
    return ForageConfig(seed=args.seed, episode_steps=args.episode_steps)


def qd_neat_config_from_args(args):
    return NeatConfig(seed=args.seed, eval_seeds=args.eval_seeds)


def qd_config_from_args(args):
    return QdConfig(
        seed=args.seed,
        resolution=args.resolution,
        n_init=args.n_init,
        iterations=args.iterations,
    )


def add_swarm_args(parser):
    """M4: the ant swarm + pheromone knobs. The deposit/evaporation/diffusion
    rates dominate the behaviour, so make them flags — turn `--no-pheromone` on to
    watch the trail vanish and foraging collapse to random search."""
    d = SwarmConfig()
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--n-ants", type=int, default=d.n_ants)
    parser.add_argument("--width", type=float, default=d.width)
    parser.add_argument("--height", type=float, default=d.height)
    parser.add_argument("--deposit", type=float, default=d.deposit)
    parser.add_argument("--evaporation", type=float, default=d.evaporation)
    parser.add_argument("--diffusion", type=float, default=d.diffusion)
    parser.add_argument("--episode-steps", type=int, default=d.episode_steps)
    parser.add_argument("--no-pheromone", dest="enable_pheromone", action="store_false",
                        help="ants ignore the field — pure random search (the ablation)")
    parser.set_defaults(enable_pheromone=True)
    return parser


def swarm_config_from_args(args):
    return SwarmConfig(
        seed=args.seed,
        n_ants=args.n_ants,
        width=args.width,
        height=args.height,
        deposit=args.deposit,
        evaporation=args.evaporation,
        diffusion=args.diffusion,
        episode_steps=args.episode_steps,
        enable_pheromone=args.enable_pheromone,
    )


def add_lenia_args(parser):
    d = LeniaConfig()
    parser.add_argument("--size", type=int, default=d.height, help="grid is size x size")
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--kernel-radius", type=int, default=d.kernel_radius)
    parser.add_argument("--growth-mu", type=float, default=d.growth_mu)
    parser.add_argument("--growth-sigma", type=float, default=d.growth_sigma)
    parser.add_argument("--dt", type=float, default=d.dt)
    parser.add_argument("--init", choices=["random", "gaussian"], default=d.init)
    parser.add_argument("--init-patch", type=float, default=d.init_patch)
    parser.add_argument("--init-density", type=float, default=d.init_density)
    return parser


def lenia_config_from_args(args):
    return LeniaConfig(
        height=args.size,
        width=args.size,
        seed=args.seed,
        kernel_radius=args.kernel_radius,
        growth_mu=args.growth_mu,
        growth_sigma=args.growth_sigma,
        dt=args.dt,
        init=args.init,
        init_patch=args.init_patch,
        init_density=args.init_density,
    )
