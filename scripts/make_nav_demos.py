#!/usr/bin/env python
"""Generate demonstrations for the multi-goal 2-D reaching task from its known generator.

Usage:  python scripts/make_nav_demos.py configs/nav_task.yaml
Writes  data/nav/demos.pt, results/nav_demos/stats.json, paper/figures/nav_demos.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from invdp.nav import ReachTask  # noqa: E402
from invdp.utils import ROOT, file_hash, generator, load_config, results_dir, save_json, source_hash  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    task = ReachTask(cfg["task"])
    n, gen = cfg["demos"]["n"], generator(cfg["demos"]["seed"])
    starts = task.sample_starts(n, gen)
    demo = task.sample(starts, n, gen)
    path = ROOT / cfg["demos"]["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"actions": demo["actions"].float(), "obs": starts.float(), "goal": demo["goal"],
                "endpoint": demo["endpoint"].float(), "task": cfg["task"], "config_hash": file_hash(args.config),
                "source_hash": source_hash()}, path)

    # spread of the endpoints around each goal, from a fixed start (the quantity behind the hypothesis)
    ref = task.sample(torch.zeros(2), 200_000, generator(1))
    stats = {"n": n, "goal_fraction": torch.bincount(demo["goal"], minlength=len(task.goals)).div(n).tolist(),
             "action_abs_max": float(demo["actions"].abs().max()), "action_std": float(demo["actions"].std()),
             "endpoint_std_from_origin": {}}
    for j, name in enumerate(cfg["task"]["goal_names"]):
        e = ref["endpoint"][ref["goal"] == j]
        stats["endpoint_std_from_origin"][name] = e.std(0).tolist()
    suffix = "" if task.kind == "linear" else f"_{task.kind}"  # one figure / stats file per dynamics
    save_json(stats, results_dir(f"nav_demos{suffix}") / "stats.json")
    print(stats)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    pos = task.positions(starts[:300], demo["actions"][:300])
    for i in range(len(pos)):
        p = torch.cat([starts[i:i + 1], pos[i]])
        ax.plot(p[:, 0], p[:, 1], lw=0.5, alpha=0.4, color="#1f3f8f")
    ax.scatter(task.goals[:, 0], task.goals[:, 1], marker="x", color="#c0392b", zorder=3)
    ax.set_aspect("equal")
    ax.set_title(f"{task.kind} demonstrations (300 of {n // 1000}k)", fontsize=9)
    fig.tight_layout()
    out = ROOT / "paper" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"nav_demos{suffix}.png", dpi=200)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
