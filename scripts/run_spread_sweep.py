#!/usr/bin/env python
"""Goal-selection bias vs spread ratio with an exact prior score (see configs/ext_spread_sweep.yaml).

Usage:  python scripts/run_spread_sweep.py configs/ext_spread_sweep.yaml
Writes  results/ext_spread_sweep/r<ratio>/<method>/seed_k/metrics.json,
        results/summary/ext_spread_sweep.md, paper/figures/spread_sweep.png
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from invdp.exact import gmm_linear_posterior  # noqa: E402
from invdp.methods import DPS, PiGDM, Projection  # noqa: E402
from invdp.metrics import mode_masses, tv  # noqa: E402
from invdp.operators import Mask  # noqa: E402
from invdp.priors import GMMPrior  # noqa: E402
from invdp.sampler import sample  # noqa: E402
from invdp.utils import ROOT, combined_hash, generator, git_commit, load_config, results_dir, save_json, source_hash  # noqa: E402


def prior_for(cfg, ratio):
    stds = [[(cfg["tight_std"] * (ratio if j == cfg["wide"] else 1.0)) if v is None else v for v in row]
            for j, row in enumerate(cfg["prior"]["stds"])]
    return GMMPrior.from_stds(cfg["prior"]["weights"], cfg["prior"]["means"], stds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    exp, wide = cfg["experiment"], cfg["wide"]
    if len(cfg["seeds"]) < 2:
        sys.exit("the hypothesis checks need at least 2 seeds (seed std)")
    stamp = {"config": args.config, "inputs_hash": combined_hash(args.config), "source_hash": source_hash(),
             "commit": git_commit()}
    meas = cfg["measurement"]
    y, sigma = torch.tensor(meas["y"], dtype=torch.float64), meas["sigma_y"]
    methods = [PiGDM(sigma), Projection()] + [DPS(z) for z in cfg["dps_zetas"]]

    table = {}
    for ratio in cfg["ratios"]:
        prior = prior_for(cfg, ratio)
        op = Mask(prior.dim, meas["keep"])
        post = gmm_linear_posterior(prior, op, y, sigma)
        exact = mode_masses(post.sample(cfg["exact"]["n_samples"], generator(cfg["exact"]["seed"])), prior)
        rdir = f"r{ratio:g}"
        save_json({"mode_masses": exact.tolist(), "posterior_weights": post.weights.tolist(), **stamp},
                  results_dir(exp, rdir) / "exact.json")
        table[ratio] = {"exact_wide": float(exact[wide])}
        for m in methods:
            rows = []
            for seed in cfg["seeds"]:
                x = sample(prior, op, y, m, cfg["sampler"]["n_samples"], cfg["sampler"]["n_steps"], generator(seed))
                finite = torch.isfinite(x).all(-1)
                if not finite.all():  # a diverged run is a failure, not evidence about proportions
                    r = {"method": m.tag, "seed": seed, "failed": True, "nan_fraction": float((~finite).double().mean()), **stamp}
                    save_json(r, results_dir(exp, rdir, m.tag, f"seed_{seed}") / "metrics.json")
                    rows.append(r)
                    continue
                mm = mode_masses(x, prior)
                r = {"method": m.tag, "seed": seed, "mode_masses": mm.tolist(), "wide_share": float(mm[wide]),
                     "wide_excess": float(mm[wide] - exact[wide]), "tv_modes": tv(mm, exact),
                     "failed": False, "nan_fraction": 0.0, **stamp}
                save_json(r, results_dir(exp, rdir, m.tag, f"seed_{seed}") / "metrics.json")
                rows.append(r)
            ok = [r for r in rows if not r["failed"]]
            if len(ok) < 2:  # too few finite runs: this setting counts as failed everywhere it is used
                table[ratio][m.tag] = {k: (float("nan"), float("nan")) for k in ("wide_share", "wide_excess", "tv_modes")}
            else:
                table[ratio][m.tag] = {k: (statistics.fmean(r[k] for r in ok), statistics.stdev(r[k] for r in ok))
                                       for k in ("wide_share", "wide_excess", "tv_modes")}
            table[ratio][m.tag]["failed_seeds"] = len(rows) - len(ok)
            print(f"[ratio {ratio:g}] {m.tag:14s} wide {table[ratio][m.tag]['wide_share'][0]:.3f} "
                  f"(exact {table[ratio]['exact_wide']:.3f}) TV {table[ratio][m.tag]['tv_modes'][0]:.3f}", flush=True)
    save_json({"table": {str(k): v for k, v in table.items()}, **stamp}, results_dir(exp) / "table.json")
    summarize(cfg, table)
    plot(cfg, table)


def summarize(cfg, table):
    ratios, tol = cfg["ratios"], cfg["tolerance"]
    dps_tags = [DPS(z).tag for z in cfg["dps_zetas"]]
    lines = ["# Goal-selection bias vs spread ratio (exact prior score, 5 seeds, mean ± std)", "",
             "Wide-goal share of the samples (exact posterior in the first column); TV = mode-mass total variation.", "",
             "| ratio | exact | ΠGDM | projection | best DPS ζ (TV) | " + " | ".join(f"DPS ζ={z:g} TV" for z in cfg["dps_zetas"]) + " |",
             "|" + "---|" * (5 + len(dps_tags))]
    for r in ratios:
        t = table[r]
        best = min(dps_tags, key=lambda g: t[g]["tv_modes"][0])
        lines.append(f"| {r:g} | {t['exact_wide']:.3f} | {t['pigdm']['wide_share'][0]:.3f} ± {t['pigdm']['wide_share'][1]:.3f} | "
                     f"{t['projection']['wide_share'][0]:.3f} ± {t['projection']['wide_share'][1]:.3f} | "
                     f"{best[len('dps_zeta'):]} ({t[best]['tv_modes'][0]:.3f}) | " +
                     " | ".join(f"{t[g]['tv_modes'][0]:.3f}" for g in dps_tags) + " |")
    lines += ["", "## Hypothesis checks", ""]
    lo, hi = min(ratios), max(ratios)  # the pre-registered comparison: smallest vs largest ratio
    for tag, name in (("pigdm", "ΠGDM"), ("projection", "projection")):
        e_lo, s_lo = table[lo][tag]["wide_excess"]
        e_hi, s_hi = table[hi][tag]["wide_excess"]
        grows = e_hi - e_lo > 2 * max(s_lo, s_hi)
        over = e_hi > 2 * s_hi  # over-selection needs a positive excess at the largest ratio
        verdict = ("supports" if grows and over else
                   "rejects (excess does not grow beyond 2 seed std)" if not grows else "rejects (no positive excess)")
        lines.append(f"- {name}: wide-goal excess {e_lo:+.3f} ± {s_lo:.3f} at ratio {lo:g} → {e_hi:+.3f} ± {s_hi:.3f} at ratio {hi:g}: {verdict}")
    passes = lambda r, g: table[r][g]["tv_modes"][0] <= tol  # noqa: E731  (NaN, i.e. failed, never passes)
    shared = [g for g in dps_tags if all(passes(r, g) for r in ratios)]
    uncovered = [r for r in ratios if not any(passes(r, g) for g in dps_tags)]
    worst = {g: max(table[r][g]["tv_modes"][0] for r in ratios) for g in dps_tags}
    if shared:
        verdict = "rejects 'DPS needs retuning' (one step size works everywhere)"
    elif uncovered:
        verdict = f"inconclusive: no tested step size reaches TV ≤ {tol} at ratios {uncovered}"
    else:
        verdict = "supports 'DPS needs retuning' (every ratio has a passing step size, none is shared)"
    lines.append(f"- DPS: fixed step sizes with TV ≤ {tol} at every ratio: {', '.join(g[len('dps_zeta'):] for g in shared) or 'none'} "
                 f"(worst-case TV per ζ: " + ", ".join(f"{g[len('dps_zeta'):]}: {v:.3f}" for g, v in worst.items()) + f") → {verdict}")
    out = ROOT / "results" / "summary"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{cfg['experiment']}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot(cfg, table):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ratios = cfg["ratios"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax = axes[0]
    ax.plot(ratios, [table[r]["exact_wide"] for r in ratios], "k--", lw=1.5, label="exact")
    for tag, name, c in (("pigdm", "ΠGDM", "#00a888"), ("projection", "projection", "#6a4ce2")):
        m = [table[r][tag]["wide_share"][0] for r in ratios]
        s = [table[r][tag]["wide_share"][1] for r in ratios]
        ax.errorbar(ratios, m, yerr=s, marker="o", ms=4, lw=1.5, capsize=2, color=c, label=name)
    ax.set_xlabel("spread ratio (wide / tight x-std)")
    ax.set_ylabel("wide-goal share")
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    blues = plt.cm.Blues([0.35 + 0.65 * i / max(1, len(cfg["dps_zetas"]) - 1) for i in range(len(cfg["dps_zetas"]))])
    for z, c in zip(cfg["dps_zetas"], blues):
        g = DPS(z).tag
        ax.errorbar(ratios, [table[r][g]["tv_modes"][0] for r in ratios], yerr=[table[r][g]["tv_modes"][1] for r in ratios],
                    marker="o", ms=3, lw=1.2, capsize=2, color=c, label=f"ζ={z:g}")
    ax.axhline(cfg["tolerance"], color="0.5", lw=1, ls=":")
    ax.set_xlabel("spread ratio")
    ax.set_ylabel("DPS mode-mass TV")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    fig.tight_layout()
    out = ROOT / "paper" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "spread_sweep.png", dpi=200)
    fig.savefig(out / "spread_sweep.pdf")


if __name__ == "__main__":
    main()
