#!/usr/bin/env python
"""Trajectory diversity of the importance-sampling reference posterior, to compare with the samplers' diversity.

The reference is the demonstration generator reweighted by the measurement likelihood; k trajectories are drawn
from it by weighted resampling (multiplicities kept) and the mean pairwise distance over slot pairs that come from
different source trajectories is averaged over 10 reproducible resamples (mean ± std). Limitation: the generator is also the proposal, so a posterior mode the
generator almost never visits would be missed even with a large ESS; rows with ESS < 10 k are not reported.
Usage:  python scripts/analysis/reference_diversity.py configs/ext_nav.yaml [configs/ext_nav_unicycle.yaml ...]
Writes  results/summary/reference_diversity.{md,json}
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from invdp.nav import ReachTask  # noqa: E402
from invdp.utils import ROOT, combined_hash, generator, load_config, save_json  # noqa: E402


def inputs_hash(config_paths):
    """Hash over each experiment config and its task config (the reference depends on nothing else)."""
    files = []
    for p in config_paths:
        files += [p, load_config(p)["task_config"]]
    return combined_hash(*files)

sys.path.insert(0, str(ROOT / "scripts"))
from run_nav import target_of  # noqa: E402


def main():
    lines = ["# Trajectory diversity of the reference posterior (generator IS, weighted resampling)", "",
             "| experiment | scenario | ESS | reference diversity (10 resamples) | distinct per resample |", "|---|---|---|---|---|"]
    table = {"inputs_hash": inputs_hash(sys.argv[1:]), "rows": {}}
    for path in sys.argv[1:]:
        cfg = load_config(path)
        task = ReachTask(load_config(cfg["task_config"])["task"])
        o = torch.tensor(cfg["start"], dtype=torch.float64)
        r = cfg["reference"]
        demo = task.sample(o, r["n_generator"], generator(r["seed"]))
        k = cfg["diversity_samples"]
        for sc in cfg["scenarios"]:
            op, y = task.operator(o, sc["kind"], sc.get("waypoint")), target_of(sc)
            w = torch.softmax(-0.5 * ((y - op(demo["actions"])) ** 2).sum(-1) / sc["sigma_y"] ** 2, 0)
            ess = float(1.0 / (w ** 2).sum())
            if ess < 10 * k:
                lines.append(f"| {cfg['experiment']} | {sc['name']} | {ess:.0f} | n/a (ESS too small) | |")
                continue
            divs, distinct = [], []
            for rep in range(10):
                idx = torch.multinomial(w, k, replacement=True, generator=generator(1000 * rep + 7))
                pos = task.positions(o, demo["actions"][idx]).reshape(k, -1)
                d = torch.cdist(pos, pos) / math.sqrt(task.H)
                other = idx[:, None] != idx[None, :]  # pairs of distinct source trajectories
                divs.append(float(d[other].mean()))
                distinct.append(len(idx.unique()))
            d = torch.tensor(divs)
            table["rows"].setdefault(cfg["experiment"], {})[sc["name"]] = {"ess": ess, "diversity": float(d.mean()), "std": float(d.std())}
            lines.append(f"| {cfg['experiment']} | {sc['name']} | {ess:.0f} | {d.mean():.3f} ± {d.std():.3f} | "
                         f"{min(distinct)}–{max(distinct)} of {k} |")
    out = ROOT / "results" / "summary" / "reference_diversity.md"
    out.write_text("\n".join(lines) + "\n")
    save_json(table, out.with_suffix(".json"))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
