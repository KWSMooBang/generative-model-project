#!/usr/bin/env python
"""Average per-seed metrics into results/summary/<experiment>.{csv,md}. Paper tables come only from here.

Usage:  python scripts/aggregate.py configs/repro_fig1.yaml

Only the methods and seeds listed in the config are used, and only runs whose config hash matches the
exact reference's. Missing or stale runs and mixed code versions are reported in the summary.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from invdp.build import build_method  # noqa: E402
from invdp.utils import ROOT, file_hash, load_config  # noqa: E402

MIN_ESS = 1000


def mean_std(values):
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    exp = cfg["experiment"]
    base = ROOT / "results" / exp
    exact = json.loads((base / "exact" / "metrics.json").read_text())
    ref_hash = exact.get("config_hash")
    if ref_hash != file_hash(args.config):
        sys.exit(f"results/{exp} was produced from a different config than {args.config} "
                 f"(reference config hash {ref_hash}); rerun scripts/run_inverse.py {args.config} first")
    sigma_y = float(cfg["measurement"]["sigma_y"])
    target = cfg.get("target", {})
    named = [k for k in (cfg.get("named_modes") or {}) if k in exact]
    keys = named + (["tv_modes"] if "mode_masses" in exact else []) + ["residual_mean"]

    notes, sources = [], {exact.get("source_hash")}
    rows = [{"method": "exact", "name": "exact", "n_seeds": 1,
             **{k: (exact[k], 0.0) for k in keys if k != "tv_modes"},
             **({"tv_modes": (0.0, 0.0)} if "tv_modes" in keys else {})}]
    seen = set()
    for mcfg in cfg["methods"]:
        tag = build_method(mcfg, sigma_y).tag
        if tag in seen:
            continue
        seen.add(tag)
        runs, missing, stale = [], [], []
        for seed in cfg["seeds"]:
            f = base / tag / f"seed_{seed}" / "metrics.json"
            if not f.exists():
                missing.append(seed)
                continue
            r = json.loads(f.read_text())
            if r.get("config_hash") == ref_hash:
                runs.append(r)
            else:
                stale.append(seed)
        if missing:
            notes.append(f"{tag}: no run for seeds {missing}")
        if stale:
            notes.append(f"{tag}: ignored seeds {stale} (run with a different config than the reference)")
        if runs:
            sources |= {r.get("source_hash") for r in runs}
            rows.append({"method": tag, "name": runs[0]["name"], "n_seeds": len(runs),
                         **{k: mean_std([r[k] for r in runs]) for k in keys}})
    if len(sources) > 1:
        notes.append(f"runs come from {len(sources)} different code versions (source hashes {sorted(map(str, sources))})")

    ref = exact["reference"]
    ref_line = f"Reference: {ref['kind']}, {ref['n']} samples"
    if ref["kind"] == "importance":
        ref_line += f", ESS {ref['ess']:.0f}"
        if ref["ess"] < MIN_ESS:
            notes.append(f"importance-sampling reference has ESS {ref['ess']:.0f} < {MIN_ESS}: do not trust the "
                         "exact row or the tv_modes column, which is measured against it")
    if "posterior_weights" in ref:
        ref_line += ". Posterior component weights " + ", ".join(f"{w:.3f}" for w in ref["posterior_weights"])
    ref_line += ". Mode masses are fractions of samples in each component's MAP region."

    out = ROOT / "results" / "summary"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{exp}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "n_seeds"] + [f"{k}_{s}" for k in keys for s in ("mean", "std")])
        for r in rows:
            w.writerow([r["method"], r["n_seeds"]] + [f"{v:.4f}" for k in keys for v in r[k]])

    head = ["method", "seeds"] + [f"{k} (lecture)" if k in target else k for k in keys]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [r["method"], str(r["n_seeds"])]
        for k in keys:
            m, s = r[k]
            cell = f"{m:.3f}" if r["n_seeds"] == 1 else f"{m:.3f} ± {s:.3f}"
            if k in target and r["name"] in target[k]:
                cell += f" ({target[k][r['name']]:.2f})"
            cells.append(cell)
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", ref_line] + [f"WARNING: {n}" for n in notes]
    md = "\n".join(lines) + "\n"
    (out / f"{exp}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
