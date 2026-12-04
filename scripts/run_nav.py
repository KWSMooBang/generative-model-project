#!/usr/bin/env python
"""Extension: training-free goal and constraint conditioning of the reaching Diffusion Policy.

Usage:  python scripts/run_nav.py configs/ext_nav.yaml [--device cuda] [--stage all|main|sweeps|summary]
Writes  results/ext_nav/{references,<prior>/<scenario>/<method>/seed_k,sweeps/...}/*.json,
        results/summary/ext_nav.md, paper/figures/nav_trajectories.png
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from invdp.exact import gmm_linear_posterior  # noqa: E402
from invdp.methods import DPS, PiGDM, Projection, Unguided  # noqa: E402
from invdp.nav import ReachTask  # noqa: E402
from invdp.nets.temporal_cnn import TemporalCNN  # noqa: E402
from invdp.operators import MatrixOperator  # noqa: E402
from invdp.priors import LearnedPrior  # noqa: E402
from invdp.sampler import sample  # noqa: E402
from invdp.utils import (ROOT, combined_hash, file_hash, generator, git_commit, load_config, results_dir,  # noqa: E402
                         save_json, source_hash, sync)

BACKPROP = {"dps": True, "pigdm": True, "projection": False, "unguided": False}
MIN_ESS = 1000


# ---------------------------------------------------------------- scenario helpers
def target_of(sc):
    return torch.tensor(sc["target"], dtype=torch.float64)


def errors(yhat, target, kind):
    """Per-sample distance of each constrained point to its target, (n, P)."""
    if kind == "endpoint_x":
        return (yhat - target).abs()
    return (yhat - target).reshape(len(yhat), -1, 2).norm(dim=-1)


def diversity(pos, k):
    """Mean pairwise RMS distance between k trajectories (positions over all steps); None with fewer than 2."""
    sub = pos[:k].reshape(min(k, len(pos)), -1)
    m = len(sub)
    if m < 2:
        return None
    d = torch.cdist(sub, sub) / math.sqrt(pos.shape[1])
    return float(d.sum() / (m * (m - 1)))


def metrics(task, cfg, o, A, op, sc, y_obs, sigma, weights=None):
    """Constraint metrics of action chunks A (n, 2H); weights turn it into a reference (importance sampling)."""
    A = A.detach().to("cpu", torch.float64)
    w = torch.full((len(A),), 1.0 / len(A), dtype=torch.float64) if weights is None else weights.to(torch.float64)
    yhat = op(A)
    err = errors(yhat, target_of(sc), sc["kind"])
    res = ((y_obs.to(torch.float64) - yhat) ** 2).sum(-1) / (yhat.shape[-1] * sigma ** 2)
    pos = task.positions(o, A)
    end = pos[:, -1]
    goal = task.assign_goal(end)
    off = torch.cdist(end, task.goals).min(-1).values > cfg["off_support_radius"]
    # constraint_error: mean distance of the constrained points (endpoint, x-coordinate or waypoint) to their targets
    out = {"success": float((w * (err < cfg["success_radius"]).all(-1)).sum()),
           "constraint_error": float((w * err.mean(-1)).sum()),
           "residual_norm": float((w * res).sum()),
           "off_support": float((w * off).sum()),
           "goal_freq": torch.zeros(len(task.goals), dtype=torch.float64).index_add_(0, goal, w).tolist()}
    if weights is None:
        out["diversity"] = diversity(pos, cfg["diversity_samples"])
    else:
        out["ess"] = float(1.0 / (w ** 2).sum())
    return out


def make_method(name, sigma, zeta):
    if name == "dps":
        return DPS(zeta)
    if name == "pigdm":
        return PiGDM(sigma)
    return {"unguided": Unguided, "projection": Projection}[name]()


def timed_sample(prior, op, y, method, n, n_steps, seed):
    sync(prior.device)
    t0 = time.time()
    x = sample(prior, op, y, method, n, n_steps, generator(seed))
    sync(prior.device)
    return x, (time.time() - t0) / n


def load_policy(cfg, seed, device, task, o, expected_hash=None):
    path = ROOT / cfg["policy_checkpoint"].format(seed=seed)
    if expected_hash is not None and file_hash(path) != expected_hash:
        sys.exit(f"{path} changed during the run; rerun from --stage main")
    ck = torch.load(path, map_location=device)
    if ck["task"] != load_config(cfg["task_config"])["task"]:
        sys.exit(f"policy seed {seed} was trained with different task settings than {cfg['task_config']}; retrain it")
    net = TemporalCNN(**ck["model"])
    net.load_state_dict(ck["state_dict"])
    net.to(device).eval().requires_grad_(False)
    return LearnedPrior(net, dim=task.dim, prediction=ck["prediction"], cond=o.to(device, torch.float32), device=device)


class Runner:
    def __init__(self, cfg, cfg_path, device):
        self.cfg, self.dev = cfg, torch.device(device)
        self.task = ReachTask(load_config(cfg["task_config"])["task"])
        self.o = torch.tensor(cfg["start"], dtype=torch.float64)
        if cfg["diversity_samples"] < 2:
            sys.exit("diversity_samples must be at least 2")
        ckpts = [ROOT / cfg["policy_checkpoint"].format(seed=s) for s in cfg["seeds"]] if "learned" in cfg["priors"] else []
        self.ckpt_hash = {s: file_hash(p) for s, p in zip(cfg["seeds"], ckpts)}  # policies are checked against these
        # inputs_hash identifies everything a result depends on: this config, the task config and the policies
        self.stamp = {"config": cfg_path, "config_hash": file_hash(cfg_path), "source_hash": source_hash(),
                      "commit": git_commit(), "inputs_hash": combined_hash(cfg_path, cfg["task_config"], *ckpts)}
        self.exp = cfg["experiment"]
        self._gmm = None

    def load_checked(self, *parts):
        """Read a cached artifact (tuning, references) and refuse it if it came from other inputs."""
        d = json.loads((ROOT / "results" / self.exp / Path(*parts)).read_text())
        if d.get("inputs_hash") != self.stamp["inputs_hash"]:
            sys.exit(f"results/{self.exp}/{'/'.join(parts)} was produced from other inputs; rerun --stage main")
        return d

    def applicable(self, name, sc):
        """Projection needs a pseudo-inverse, which nonlinear dynamics do not have."""
        return not (name == "projection" and not self.op(sc).has_pinv)

    def scen(self, name):
        pool = self.cfg["scenarios"] + self.cfg["dps_tuning"]["scenarios"]
        return next(s for s in pool if s["name"] == name)

    def op(self, sc):
        return self.task.operator(self.o, sc["kind"], sc.get("waypoint"))

    def gmm(self):
        if self._gmm is None:
            r = self.cfg["reference"]
            self._gmm = self.task.fit_gmm(self.o, r["n_gmm_fit"], generator(r["seed"] + 1))
        return self._gmm

    def prior(self, kind, seed):
        if kind == "learned":
            return load_policy(self.cfg, seed, self.dev, self.task, self.o, self.ckpt_hash.get(seed))
        return self.gmm()

    def run(self, prior, sc, method, seed, n_steps=None, y_obs=None, sigma=None):
        sigma = sc["sigma_y"] if sigma is None else sigma
        y_obs = target_of(sc) if y_obs is None else y_obs
        op = self.op(sc)
        A, sec = timed_sample(prior, op, y_obs, method, self.cfg["n_samples"], n_steps or self.cfg["n_steps"], seed)
        m = metrics(self.task, self.cfg, self.o, A, op, sc, y_obs if y_obs.dim() > 1 else y_obs.expand(len(A), -1), sigma)
        m.update({"sec_per_sample": sec, "n_steps": n_steps or self.cfg["n_steps"],
                  "backward_passes_per_sample": (n_steps or self.cfg["n_steps"]) if BACKPROP[method.name] else 0,
                  "method": method.tag, "seed": seed, **self.stamp})
        return m, A

    # ------------------------------------------------------------ stages
    def tune_dps(self, kind):
        tc, prior, scores = self.cfg["dps_tuning"], self.prior(kind, self.cfg["seeds"][0]), {}
        for z in tc["zetas"]:
            ms = [self.run(prior, sc, DPS(z), self.cfg["seeds"][0])[0] for sc in tc["scenarios"]]
            scores[f"{z:g}"] = {"success": statistics.fmean(m["success"] for m in ms),
                                "constraint_error": statistics.fmean(m["constraint_error"] for m in ms)}
            print(f"[{kind}] tune DPS zeta={z:g}: {scores[f'{z:g}']}", flush=True)
        best = max(scores, key=lambda z: (scores[z]["success"], -scores[z]["constraint_error"]))
        save_json({"scores": scores, "chosen": float(best), **self.stamp}, results_dir(self.exp, kind) / "dps_tuning.json")
        return float(best)

    def references(self):
        r, out = self.cfg["reference"], {}
        demo = self.task.sample(self.o, r["n_generator"], generator(r["seed"]))
        policy_samples = {}
        for seed in (self.cfg["seeds"] if "learned" in self.cfg["priors"] else []):
            prior = self.prior("learned", seed)
            A, _ = timed_sample(prior, self.task.dynamics(self.o), torch.zeros(2), Unguided(), r["n_policy"],
                                self.cfg["n_steps"], 10_000 + seed)
            policy_samples[seed] = A.to("cpu", torch.float64)
        for sc in self.cfg["scenarios"]:
            op, y = self.op(sc), target_of(sc)
            logw = lambda A: -0.5 * ((y - op(A)) ** 2).sum(-1) / sc["sigma_y"] ** 2  # noqa: E731
            w = torch.softmax(logw(demo["actions"]), 0)
            gen_ref = metrics(self.task, self.cfg, self.o, demo["actions"], op, sc, y.expand(len(w), -1), sc["sigma_y"], w)
            gen_ref["latent_goal_freq"] = torch.zeros(len(self.task.goals), dtype=torch.float64).index_add_(0, demo["goal"], w).tolist()
            pol = [metrics(self.task, self.cfg, self.o, A, op, sc, y.expand(len(A), -1), sc["sigma_y"],
                           torch.softmax(logw(A), 0)) for A in policy_samples.values()]
            if isinstance(op, MatrixOperator):  # linear dynamics: closed-form posterior of the fitted mixture
                gmm_post = gmm_linear_posterior(self.gmm(), op, y, sc["sigma_y"]).sample(r["n_gmm_fit"], generator(r["seed"] + 2))
                gmm_ref = metrics(self.task, self.cfg, self.o, gmm_post, op, sc, y.expand(len(gmm_post), -1), sc["sigma_y"])
                gmm_ref["kind"] = "closed_form"
            else:  # nonlinear dynamics: importance sampling from the fitted mixture
                A = self.gmm().sample(r["n_gmm_fit"], generator(r["seed"] + 2))
                gmm_ref = metrics(self.task, self.cfg, self.o, A, op, sc, y.expand(len(A), -1), sc["sigma_y"],
                                  torch.softmax(logw(A), 0))
                gmm_ref["kind"] = "importance"
            out[sc["name"]] = {"generator_is": gen_ref, "policy_is": pol, "gmm_fit_exact": gmm_ref}
            print(f"[ref {sc['name']}] generator success {gen_ref['success']:.3f} ESS {gen_ref['ess']:.0f}; "
                  f"policy ESS {[round(p['ess']) for p in pol]}", flush=True)
        # importance-sampling references are not computed for the noise sweep (one noisy y per sample)
        save_json({**out, **self.stamp}, results_dir(self.exp, "references") / "references.json")

    def main_runs(self):
        traj = {}
        for kind in self.cfg["priors"]:
            zeta = self.tune_dps(kind)
            for seed in self.cfg["seeds"]:
                prior = self.prior(kind, seed)
                for sc in self.cfg["scenarios"]:
                    for name in (n for n in self.cfg["methods"] if self.applicable(n, sc)):
                        m, A = self.run(prior, sc, make_method(name, sc["sigma_y"], zeta), seed)
                        m["zeta"] = zeta if name == "dps" else None
                        save_json(m, results_dir(self.exp, kind, sc["name"], name, f"seed_{seed}") / "metrics.json")
                        if kind == "learned" and seed == self.cfg["seeds"][0]:
                            traj[(sc["name"], name)] = self.task.positions(self.o, A[:100].to("cpu", torch.float64))
                print(f"[{kind} seed {seed}] done", flush=True)
        if traj:
            self.plot_trajectories(traj)

    def sweeps(self):
        zeta = self.load_checked("learned", "dps_tuning.json")["chosen"]
        for sweep, spec in self.cfg["sweeps"].items():
            for seed in self.cfg["seeds"]:
                prior = self.prior("learned", seed)
                for sname in spec["scenarios"]:
                    sc = self.scen(sname)
                    for v in spec["values"]:
                        runs = []
                        if sweep == "dps_zeta":
                            runs = [("dps", DPS(v), {})]
                        elif sweep == "pigdm_sigma_scale":
                            runs = [("pigdm", PiGDM(sc["sigma_y"] * v), {})]
                        elif sweep == "noise":
                            noise = torch.randn(self.cfg["n_samples"], len(sc["target"]), generator=generator(30_000 + seed),
                                                dtype=torch.float64)
                            y_obs = target_of(sc) + v * noise
                            runs = [(n, make_method(n, v, zeta), {"y_obs": y_obs, "sigma": v}) for n in self.cfg["methods"]
                                    if self.applicable(n, sc)]
                        elif sweep == "steps":
                            runs = [(n, make_method(n, sc["sigma_y"], zeta), {"n_steps": v}) for n in self.cfg["methods"]
                                    if self.applicable(n, sc)]
                        for name, method, kw in runs:
                            m, _ = self.run(prior, sc, method, seed, **kw)
                            m["sweep_value"] = v
                            save_json(m, results_dir(self.exp, "sweeps", sweep, sname, f"{v:g}", name, f"seed_{seed}") / "metrics.json")
                print(f"[sweep {sweep} seed {seed}] done", flush=True)

    # ------------------------------------------------------------ outputs
    def plot_trajectories(self, traj):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        scen = [s for s in self.cfg["scenarios"] if s["name"] in
                ("goal_near_right", "goal_between", "goal_ood", "x_only_right", "waypoint_far_left")]
        methods = [m for m in self.cfg["methods"] if any(k[1] == m for k in traj)]  # skipped methods have no panel
        fig, axes = plt.subplots(len(scen), len(methods), figsize=(2.2 * len(methods), 2.2 * len(scen)),
                                 sharex=True, sharey=True, squeeze=False)
        for i, sc in enumerate(scen):
            for j, name in enumerate(methods):
                ax = axes[i, j]
                for p in traj[(sc["name"], name)]:
                    p = torch.cat([self.o[None], p])
                    ax.plot(p[:, 0], p[:, 1], lw=0.4, alpha=0.35, color="#1f3f8f")
                ax.scatter(self.task.goals[:, 0], self.task.goals[:, 1], marker="x", s=12, color="0.5", zorder=3)
                t = target_of(sc)
                if sc["kind"] == "endpoint_x":
                    ax.axvline(float(t[0]), color="#c0392b", lw=0.8)
                else:
                    ax.scatter(t.reshape(-1, 2)[:, 0], t.reshape(-1, 2)[:, 1], marker="o", s=18, color="#c0392b", zorder=4)
                if i == 0:
                    ax.set_title({"pigdm": "ΠGDM", "dps": "DPS"}.get(name, name), fontsize=9)
                if j == 0:
                    ax.set_ylabel(sc["name"], fontsize=8)
                ax.set_xlim(-1.8, 2.8)
                ax.set_ylim(-0.5, 3.0)
                ax.set_xticks([])
                ax.set_yticks([])
        fig.tight_layout()
        out = ROOT / "paper" / "figures"
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"{self.exp}_trajectories.png", dpi=200)  # one figure per experiment

    def collect(self, *parts):
        """Runs under results/<exp>/<parts...>/seed_k for the configured seeds, keeping only this config's runs."""
        runs, notes = [], []
        for seed in self.cfg["seeds"]:
            f = ROOT / "results" / self.exp / Path(*map(str, parts)) / f"seed_{seed}" / "metrics.json"
            if not f.exists():
                notes.append(f"{'/'.join(map(str, parts))} seed {seed}: missing")
                continue
            r = json.loads(f.read_text())
            if r.get("inputs_hash") == self.stamp["inputs_hash"]:
                runs.append(r)
            else:
                notes.append(f"{'/'.join(map(str, parts))} seed {seed}: stale (other config, task or policy)")
        return runs, notes

    def summary(self):
        def ms(runs, k, fmt="{:.3f}"):
            v = [r[k] for r in runs if r.get(k) is not None]
            if not v:
                return "n/a"
            s = statistics.stdev(v) if len(v) > 1 else 0.0
            return (fmt + " ± " + fmt).format(statistics.fmean(v), s)

        def freq(runs):
            f = torch.tensor([r["goal_freq"] for r in runs]).mean(0)
            return " / ".join(f"{x:.2f}" for x in f)

        refs = self.load_checked("references", "references.json")
        names = self.task_cfg_names()
        lines, notes = ["# Extension results (start o = %s, %d samples per run, %d steps)" %
                        (self.cfg["start"], self.cfg["n_samples"], self.cfg["n_steps"]), ""], []
        for kind in self.cfg["priors"]:
            tune = self.load_checked(kind, "dps_tuning.json")
            lines += [f"## Prior: {kind} (DPS zeta = {tune['chosen']:g}, tuned on held-out goals)", "",
                      "| scenario | method | success | constraint error | residual/(m σ²) | off-support | diversity | ms/sample | goal freq (" + " / ".join(names) + ") |",
                      "|" + "---|" * 9]
            for sc in self.cfg["scenarios"]:
                ref = refs[sc["name"]]
                if kind == "learned":
                    g = ref["generator_is"]
                    flag = "" if g["ess"] >= MIN_ESS else " (low ESS)"
                    lines.append(f"| {sc['name']} | reference (generator IS, ESS {g['ess']:.0f}){flag} | {g['success']:.3f} | {g['constraint_error']:.3f} | "
                                 f"{g['residual_norm']:.2f} | {g['off_support']:.3f} | | | {' / '.join(f'{x:.2f}' for x in g['goal_freq'])} |")
                    pol = ref["policy_is"]
                    ess = [p["ess"] for p in pol]
                    lines.append(f"| | learned prior (policy IS, ESS {min(ess):.0f}–{max(ess):.0f}) | "
                                 f"{statistics.fmean(p['success'] for p in pol):.3f} | {statistics.fmean(p['constraint_error'] for p in pol):.3f} | | | | | "
                                 f"{' / '.join(f'{x:.2f}' for x in torch.tensor([p['goal_freq'] for p in pol]).mean(0))} |")
                else:
                    g = ref["gmm_fit_exact"]
                    label = "exact (closed form)" if g.get("kind", "closed_form") == "closed_form" else f"reference (mixture IS, ESS {g['ess']:.0f})" + ("" if g["ess"] >= MIN_ESS else " (low ESS)")
                    div = f"{g['diversity']:.3f}" if g.get("diversity") is not None else ""
                    lines.append(f"| {sc['name']} | {label} | {g['success']:.3f} | {g['constraint_error']:.3f} | "
                                 f"{g['residual_norm']:.2f} | {g['off_support']:.3f} | {div} | | {' / '.join(f'{x:.2f}' for x in g['goal_freq'])} |")
                for name in (n for n in self.cfg["methods"] if self.applicable(n, sc)):
                    runs, nt = self.collect(kind, sc["name"], name)
                    notes += nt
                    if runs:
                        lines.append(f"| | {name} | {ms(runs, 'success')} | {ms(runs, 'constraint_error')} | {ms(runs, 'residual_norm', '{:.2f}')} | "
                                     f"{ms(runs, 'off_support')} | {ms(runs, 'diversity')} | {1e3 * statistics.fmean(r['sec_per_sample'] for r in runs):.2f} | {freq(runs)} |")
            lines.append("")
        for sweep, spec in self.cfg["sweeps"].items():
            lines += [f"## Sweep: {sweep} (learned prior)", "", "| scenario | value | method | success | constraint error | diversity | ms/sample |", "|" + "---|" * 7]
            methods = {"dps_zeta": ["dps"], "pigdm_sigma_scale": ["pigdm"]}.get(sweep, self.cfg["methods"])
            for sname in spec["scenarios"]:
                for v in spec["values"]:
                    for name in (n for n in methods if self.applicable(n, self.scen(sname))):
                        runs, nt = self.collect("sweeps", sweep, sname, f"{v:g}", name)
                        notes += nt
                        if runs:
                            lines.append(f"| {sname} | {v:g} | {name} | {ms(runs, 'success')} | {ms(runs, 'constraint_error')} | "
                                         f"{ms(runs, 'diversity')} | {1e3 * statistics.fmean(r['sec_per_sample'] for r in runs):.2f} |")
            lines.append("")
        lines += [f"WARNING: {n}" for n in notes]
        out = ROOT / "results" / "summary"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{self.exp}.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))

    def task_cfg_names(self):
        return load_config(self.cfg["task_config"])["task"]["goal_names"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--stage", default="all", choices=["all", "main", "sweeps", "summary"])
    args = ap.parse_args()
    runner = Runner(load_config(args.config), args.config, args.device)
    if args.stage in ("all", "main"):
        runner.references()
        runner.main_runs()
    if args.stage in ("all", "sweeps") and "learned" in runner.cfg["priors"]:  # sweeps use the learned policy
        runner.sweeps()
    runner.summary()


if __name__ == "__main__":
    main()
