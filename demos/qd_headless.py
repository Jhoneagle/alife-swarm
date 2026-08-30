"""Headless M5 run: illuminate the forage behaviour space with MAP-Elites and
compare it against objective-only search on the same task and budget.

    python demos/qd_headless.py --seed 0

Writes (paths relative to the repo root):
  media/qd_archive_seed<seed>.png    the illuminated MAP-Elites archive (fitness per behaviour cell)
  media/qd_compare_seed<seed>.png    behaviour coverage + best fitness vs evaluations, QD vs objective
  media/qd_showcase.json             a few behaviourally distinct elites (the demo replays them)
  runs/<timestamp>/                  resolved config + per-checkpoint coverage / best / qd-score

The headline is the gap between the two coverage curves: objective search finds a
good champion but collapses to one behaviour, while MAP-Elites keeps the best
forager of *every* style — the same peak fitness, a whole map of solutions.
"""
import argparse
import dataclasses
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib                        # noqa: E402

matplotlib.use("Agg")                    # noqa: E402
import matplotlib.pyplot as plt          # noqa: E402

from _cli import (add_qd_args, qd_config_from_args,          # noqa: E402
                  qd_forage_config_from_args, qd_neat_config_from_args)
from core.runlog import RunLogger                             # noqa: E402
from evo.qd import run_map_elites, run_objective, showcase_elites  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description="Headless MAP-Elites illumination + objective comparison (M5)"
    )
    add_qd_args(parser)
    parser.add_argument("--media-dir", default="media")
    parser.add_argument("--runs-dir", default="runs")
    args = parser.parse_args()

    forage_cfg = qd_forage_config_from_args(args)
    neat_cfg = qd_neat_config_from_args(args)
    qd_cfg = qd_config_from_args(args)
    os.makedirs(args.media_dir, exist_ok=True)

    logger = RunLogger(root=args.runs_dir)
    logger.snapshot_config({**dataclasses.asdict(qd_cfg),
                            "episode_steps": forage_cfg.episode_steps,
                            "eval_seeds": neat_cfg.eval_seeds})

    def report(kind, evals, cov, best):
        print(f"{kind:10s} evals={evals:4d} coverage={cov*100:5.1f}% best={best:5.2f}")

    archive, me_hist = run_map_elites(forage_cfg, neat_cfg, qd_cfg, on_checkpoint=report)
    obj_hist, obj_best = run_objective(forage_cfg, neat_cfg, qd_cfg, on_checkpoint=report)

    for evals, cov, best, qd in me_hist:
        logger.record(evals, coverage=cov, best_fitness=best, qd_score=qd)
    metrics_path = logger.write_metrics()

    # --- illuminated archive heatmap ------------------------------------
    arch_path = os.path.join(args.media_dir, f"qd_archive_seed{qd_cfg.seed}.png")
    grid = archive.fitness_grid()
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#101014")
    im = ax.imshow(grid, origin="lower", extent=[0, 1, 0, 1], aspect="auto", cmap=cmap)
    ax.set_xlabel("mean throttle  (slow → fast)")
    ax.set_ylabel("mean turn magnitude  (straight → wiggly)")
    ax.set_title(f"MAP-Elites archive: best forager per behaviour\n"
                 f"{len(archive.cells)} cells filled ({archive.coverage()*100:.0f}%), seed={qd_cfg.seed}")
    fig.colorbar(im, ax=ax, label="pellets eaten (fitness)")
    fig.tight_layout()
    fig.savefig(arch_path, dpi=120)
    plt.close(fig)

    # --- objective vs QD comparison -------------------------------------
    cmp_path = os.path.join(args.media_dir, f"qd_compare_seed{qd_cfg.seed}.png")
    me_e = [h[0] for h in me_hist]
    ob_e = [h[0] for h in obj_hist]
    fig, (axc, axf) = plt.subplots(1, 2, figsize=(11, 4))
    axc.plot(me_e, [h[1] * 100 for h in me_hist], color="#8ad39e", label="MAP-Elites")
    axc.plot(ob_e, [h[1] * 100 for h in obj_hist], color="#c46a6a", label="objective")
    axc.set_xlabel("evaluations")
    axc.set_ylabel("behaviour-space coverage (%)")
    axc.set_title("Diversity: QD illuminates, objective collapses")
    axc.legend()
    axc.grid(alpha=0.3)
    axf.plot(me_e, [h[2] for h in me_hist], color="#8ad39e", label="MAP-Elites")
    axf.plot(ob_e, [h[2] for h in obj_hist], color="#c46a6a", label="objective")
    axf.set_xlabel("evaluations")
    axf.set_ylabel("best fitness found (pellets)")
    axf.set_title("Peak fitness: comparable for the same budget")
    axf.legend()
    axf.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(cmp_path, dpi=120)
    plt.close(fig)

    # --- showcase elites for the interactive demo -----------------------
    show = showcase_elites(archive)
    show_path = os.path.join(args.media_dir, "qd_showcase.json")
    with open(show_path, "w", encoding="utf-8") as handle:
        json.dump([{"label": label, "fitness": fit, "bd": list(bd), "genome": g.to_dict()}
                   for label, g, fit, bd in show], handle, indent=2)

    b = archive.best()
    print(f"archive -> {arch_path}")
    print(f"compare -> {cmp_path}")
    print(f"showcase-> {show_path}  ({len(show)} elites)")
    print(f"run dir -> {logger.dir}")
    if metrics_path:
        print(f"metrics -> {metrics_path}")
    print(f"coverage: MAP-Elites={me_hist[-1][1]*100:.1f}%  objective={obj_hist[-1][1]*100:.1f}%")
    print(f"best fitness: MAP-Elites={b[1]:.2f}  objective={obj_best[1]:.2f}")


if __name__ == "__main__":
    main()
