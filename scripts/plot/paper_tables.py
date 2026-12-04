#!/usr/bin/env python
"""LaTeX tables for paper/main.tex, generated from the result files (every number has the code that made it).

Usage:  python scripts/plot/paper_tables.py
Reads   results/summary/repro_mnist.csv, results/summary/repro_fig1.md (placeholder mixture),
        results/ext_nav*/... through run_nav's hash-checked collectors, results/summary/reference_diversity.json
Writes  paper/tables/{mnist,extension,fig1}.tex
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from invdp.utils import load_config  # noqa: E402
from run_nav import Runner  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from reference_diversity import inputs_hash as refdiv_hash  # noqa: E402

OUT = ROOT / "paper" / "tables"
NAMES = {"unguided": "Unguided", "dps": "DPS", "pigdm": r"$\Pi$GDM", "projection": "Projection"}


def pm(m, s, digits=2):
    """'.73\\,{\\scriptsize$\\pm$.03}' with leading zeros dropped, as in the tables."""
    f = f"{{:.{digits}f}}"
    strip = lambda v: f.format(v).replace("0.", ".", 1) if abs(v) < 1 else f.format(v)  # noqa: E731
    return f"{strip(m)}{{\\scriptsize$\\pm${strip(s)}}}"


def mnist_table():
    cfg = load_config(ROOT / "configs" / "repro_mnist.yaml")
    sig = {t["name"]: t["sigma_y"] for t in cfg["tasks"]}
    rows = {}
    with open(ROOT / "results" / "summary" / "repro_mnist.csv") as f:
        for r in csv.DictReader(f):
            if int(r["n_seeds"]) != len(cfg["seeds"]):  # run_mnist already drops runs from other inputs
                sys.exit(f"repro_mnist {r['task']}/{r['method']}: {r['n_seeds']} of {len(cfg['seeds'])} seeds")
            rows[(r["task"], r["method"])] = {k: float(v) for k, v in r.items() if k not in ("task", "method", "n_seeds")}
    g = lambda t, m, k, d=2: pm(rows[(t, m)][f"{k}_mean"], rows[(t, m)][f"{k}_std"], d)  # noqa: E731
    lines = [r"\begin{tabular}{lccccccc}", r"\toprule",
             rf" & \multicolumn{{4}}{{c}}{{Inpainting (bottom half), $\sigma_y{{=}}{sig['inpaint_bottom']:g}$}} & "
             rf"\multicolumn{{3}}{{c}}{{Denoising, $\sigma_y{{=}}{sig['denoise']:g}$}} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}",
             r"Method & PSNR & Class acc. & Diversity & Res. & PSNR & Res. & ms \\", r"\midrule"]
    for m in ("unguided", "dps", "pigdm", "projection"):
        lines.append(f"{NAMES[m]} & {g('inpaint_bottom', m, 'psnr_sample', 1)} & {g('inpaint_bottom', m, 'class_acc')} & "
                     f"{g('inpaint_bottom', m, 'diversity', 3)} & {g('inpaint_bottom', m, 'residual_norm')} & "
                     f"{g('denoise', m, 'psnr_sample', 1)} & {g('denoise', m, 'residual_norm')} & "
                     f"{1e3 * rows[('denoise', m)]['sec_per_sample_mean']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "mnist.tex").write_text("\n".join(lines) + "\n")


def seedwise(runner, prior, scenarios, method, key):
    """Per-seed mean of `key` over scenarios (hash-checked runs), then mean and std over seeds."""
    per = []
    for i, seed in enumerate(runner.cfg["seeds"]):
        vals = []
        for sc in scenarios:
            runs, notes = runner.collect(prior, sc, method)
            if notes:
                sys.exit(f"{runner.exp}: {notes}")
            vals.append(runs[i][key])
        per.append(statistics.fmean(vals))
    return statistics.fmean(per), statistics.stdev(per)


def sweep_seedwise(runner, sweep, scenarios, value, method, key):
    per = []
    for i, _ in enumerate(runner.cfg["seeds"]):
        vals = []
        for sc in scenarios:
            runs, notes = runner.collect("sweeps", sweep, sc, f"{value:g}", method)
            if notes:
                sys.exit(f"{runner.exp}: {notes}")
            vals.append(runs[i][key])
        per.append(statistics.fmean(vals))
    return statistics.fmean(per), statistics.stdev(per)


def diversity_ratio(runner, scenarios, method, refdiv):
    per = []
    for i, _ in enumerate(runner.cfg["seeds"]):
        per.append(statistics.fmean(runner.collect("learned", sc, method)[0][i]["diversity"] / refdiv[sc] for sc in scenarios))
    return statistics.fmean(per), statistics.stdev(per)


def extension_table():
    lin = Runner(load_config("configs/ext_nav.yaml"), "configs/ext_nav.yaml", "cpu")
    uni = Runner(load_config("configs/ext_nav_unicycle.yaml"), "configs/ext_nav_unicycle.yaml", "cpu")
    refdiv = json.loads((ROOT / "results" / "summary" / "reference_diversity.json").read_text())
    if refdiv["inputs_hash"] != refdiv_hash(["configs/ext_nav.yaml", "configs/ext_nav_unicycle.yaml"]):
        sys.exit("reference_diversity.json came from other configs; rerun scripts/analysis/reference_diversity.py")
    refdiv = refdiv["rows"]
    near = load_config(uni.cfg["task_config"])["task"]["goal_names"].index("near_right")
    rl, ru = lin.load_checked("references", "references.json"), uni.load_checked("references", "references.json")
    IN, OUTS = ["goal_near_right", "goal_far_left"], ["goal_between", "goal_shifted", "goal_ood"]
    dl = {k: v["diversity"] for k, v in refdiv["ext_nav"].items()}
    du = {k: v["diversity"] for k, v in refdiv["ext_nav_unicycle"].items()}
    lines = [r"\begin{tabular}{lcccccccc}", r"\toprule",
             r" & \multicolumn{5}{c}{Linear integrator} & \multicolumn{3}{c}{Unicycle (nonlinear)} \\",
             r"\cmidrule(lr){2-6}\cmidrule(lr){7-9}",
             r"Method & Succ.\ in & Succ.\ out & Off-supp.\ out & Succ.\ noisy & Div.\,/\,ref. & Succ.\ in & Div.\,/\,ref. & Near share \\",
             r"\midrule"]
    for m in ("unguided", "dps", "pigdm", "projection"):
        cells = [pm(*seedwise(lin, "learned", IN, m, "success")), pm(*seedwise(lin, "learned", OUTS, m, "success")),
                 pm(*seedwise(lin, "learned", OUTS, m, "off_support")),
                 pm(*sweep_seedwise(lin, "noise", IN, 0.2, m, "success")),
                 "--" if m == "unguided" else pm(*diversity_ratio(lin, IN, m, dl))]
        if m == "projection":
            cells += ["n/a"] * 3
        else:
            runs, notes = uni.collect("learned", "x_only_right", m)
            if notes:
                sys.exit(f"{uni.exp}: {notes}")
            near_share = [r["goal_freq"][near] for r in runs]
            cells += [pm(*seedwise(uni, "learned", IN, m, "success")),
                      "--" if m == "unguided" else pm(*diversity_ratio(uni, IN, m, du)),
                      pm(statistics.fmean(near_share), statistics.stdev(near_share))]
        lines.append(f"{NAMES[m]} & " + " & ".join(cells) + r" \\")
    gl = lambda names, key: statistics.fmean(rl[n]["generator_is"][key] for n in names)  # noqa: E731
    gm = lambda names, key: statistics.fmean(rl[n]["gmm_fit_exact"][key] for n in names)  # noqa: E731
    lines += [r"\midrule",
              f"Reference & {gl(IN, 'success'):.2f}".replace("0.", ".") + f" & {gm(OUTS, 'success'):.2f}$^\\dagger$".replace("0.", ".")
              + f" & {gm(OUTS, 'off_support'):.2f}$^\\dagger$".replace("0.", ".") + " & -- & 1 & "
              + f"{statistics.fmean(ru[n]['generator_is']['success'] for n in IN):.2f}".replace("0.", ".") + " & 1 & "
              + f"{ru['x_only_right']['generator_is']['goal_freq'][near]:.2f}".replace("0.", ".") + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    (OUT / "extension.tex").write_text("\n".join(lines) + "\n")


def fig1_table():
    """L15 Fig. 1 targets next to our placeholder-mixture runs (to be rerun with the lecture's parameters)."""
    import re

    vals = {}
    for line in (ROOT / "results" / "summary" / "repro_fig1.md").read_text().splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) > 2 and cells[0] in ("exact", "dps_zeta0.1", "dps_zeta1", "pigdm", "projection"):
            num = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"  # complete tokens, including exponents
            nums = [float(v) for v in re.findall(num, cells[2].split("(")[0])]
            upper = (nums[0], nums[1]) if cells[0] != "exact" else (nums[0], 0.0)
            vals[cells[0]] = (upper, float(re.findall(num, cells[-1])[0]))
    keys = ("exact", "dps_zeta0.1", "dps_zeta1", "pigdm", "projection")
    s2 = load_config(ROOT / "configs" / "repro_fig1.yaml")["measurement"]["sigma_y"] ** 2  # same config as the run
    up = lambda k: f"{vals[k][0][0]:.2f}".replace("0.", ".") if k == "exact" else pm(*vals[k][0])  # noqa: E731
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"Upper-mode mass & Exact & DPS ($\zeta{=}0.1$) & DPS ($\zeta{=}1$) & $\Pi$GDM & Projection \\", r"\midrule",
             r"Lecture 15, Fig.~1 & .42 & \multicolumn{2}{c}{.18} & .41 & .47 \\",
             "Ours (placeholder mixture) & " + " & ".join(up(k) for k in keys) + r" \\",
             r"Residual\,/\,$\sigma_y^2$ (ours) & " + " & ".join(f"{vals[k][1] / s2:.2f}" for k in keys) + r" \\",
             r"\bottomrule", r"\end{tabular}"]
    (OUT / "fig1.tex").write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mnist_table()
    extension_table()
    fig1_table()
    for f in ("mnist", "extension", "fig1"):
        print(f"--- {f}.tex"), print((OUT / f"{f}.tex").read_text())


if __name__ == "__main__":
    main()
