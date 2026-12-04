"""
scheduler.py  --  Objective 2: risk-aware provisioning
=========================================================
Turns the forecaster's output into a provisioning decision and compares it,
fairly, against policies that do NOT share its structure.

Forecast-based policy (ours)
    provisioned = forecast_mean + b * h,   h = calibrated 95% upper half-width
    b = 0 -> provision the forecast; b = 1 -> provision at the calibrated 95%
    upper bound. b_cpu and b_mem are searched by NSGA-II (3 objectives).

Independent baselines (no forecaster involved)
    Static per-VM percentile  : constant per-VM level from the TRAIN split
    Reactive rolling mean+k*sd: mean + k*std of the last 4 hours
    Persistence + k*sd        : last observed value + k * rolling std

Objectives (all minimised, evaluated over the same test windows)
    wastage   : mean over cpu/mem of max(provisioned - actual, 0)
    SLA viol. : fraction of windows where cpu OR mem actual > provisioned
    energy    : 0.5*mean(cpu_prov) + 0.3*mean(mem_prov)

Comparison protocol: every family is swept over its own parameter, giving an
operating curve (wastage vs SLA violations). Policies are then compared at
EQUAL violation budgets (2%, 5%, 10%), which is the fair way to compare
provisioning rules with different knobs.

Run (after train_forecaster.py):   python scheduler.py
Outputs (results/): scheduler_pareto.csv, scheduler_operating_points.csv,
  scheduler_matched_sla.csv, scheduler_summary.csv, pareto_front_3d.png,
  pareto_front_wastage_vs_sla.png, scheduler_baseline_comparison.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM

from train_forecaster import (
    SlidingWindowDataset, load_model, mc_dropout_predict, calibrated_interval,
    eval_indices, TARGET_FEAT_IDX, SEQ_LEN, DATA_PATH, RESULTS_DIR, EVAL_N,
    SMOKE, SEED, HORIZON,
)

K1_ENERGY, K2_ENERGY = 0.5, 0.3
B_MAX = 3.0                                  # same range as the b-sweep of the comparison
POP_SIZE = 12 if SMOKE else 40
N_GEN = 5 if SMOKE else 60
SLA_BUDGETS = [0.02, 0.05, 0.10]
FAMILY_ORDER = ["Forecast + calibrated uncertainty (ours)", "Reactive rolling mean + k*std",
                "Persistence + k*std", "Static per-VM percentile"]


# =========================================================================
# Data: forecasts for a fixed set of test windows + information the
# baselines are allowed to use (history window, train-split statistics)
# =========================================================================
def build_context():
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    if SMOKE:
        keep = sorted(df["machine_id"].unique())[:30]
        df = df[df["machine_id"].isin(keep)]
    train_df = df[df["split"] == "train"]
    test_ds = SlidingWindowDataset(df[df["split"] == "test"], SEQ_LEN)
    idx = eval_indices(test_ds, EVAL_N)
    X, y = test_ds.get_batch(idx)

    model = load_model()
    mean, std = mc_dropout_predict(model, X)
    _, upper = calibrated_interval(model, mean, std, 0.95)
    half_width = np.clip(upper - mean, 0.0, None)

    c, m = TARGET_FEAT_IDX[0], TARGET_FEAT_IDX[1]          # cpu, mem channels
    ctx = {
        "actual": (y[:, 0], y[:, 1]),
        "mean": (mean[:, 0], mean[:, 1]),
        "hw": (half_width[:, 0], half_width[:, 1]),
        "last": (X[:, -1, c], X[:, -1, m]),
        "roll_mean": (X[:, :, c].mean(1), X[:, :, m].mean(1)),
        "roll_std": (X[:, :, c].std(1), X[:, :, m].std(1)),
    }
    machines = np.array(test_ds.machine_ids)[test_ds.win_machine[idx]]
    grp = train_df.groupby("machine_id")
    qs = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.925, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999, 1.0]
    cpu_tab = (grp["cpu_usage"].quantile(qs).unstack() / 100.0)
    mem_tab = (grp["mem_usage"].quantile(qs).unstack() / 100.0)
    ctx["static"] = {}
    for q in qs:
        cpu_q, mem_q = cpu_tab[q], mem_tab[q]
        ctx["static"][q] = (cpu_q.reindex(machines).fillna(cpu_q.median()).to_numpy(),
                            mem_q.reindex(machines).fillna(mem_q.median()).to_numpy())
    print(f"Scheduler evaluated on {len(idx):,} test windows "
          f"({len(np.unique(machines))} VMs), horizon = {HORIZON * 5} min")
    return ctx


# =========================================================================
# Policies and objectives
# =========================================================================
def evaluate(cpu_prov, mem_prov, ctx):
    ac, am = ctx["actual"]
    wastage = (np.clip(cpu_prov - ac, 0, None).mean() + np.clip(mem_prov - am, 0, None).mean()) / 2
    violation = float(((ac > cpu_prov) | (am > mem_prov)).mean())
    energy = K1_ENERGY * cpu_prov.mean() + K2_ENERGY * mem_prov.mean()
    return float(wastage), violation, float(energy)


def forecast_policy(b_cpu, b_mem, ctx):
    return (ctx["mean"][0] + b_cpu * ctx["hw"][0], ctx["mean"][1] + b_mem * ctx["hw"][1])


def reactive_policy(k, ctx):
    return (ctx["roll_mean"][0] + k * ctx["roll_std"][0], ctx["roll_mean"][1] + k * ctx["roll_std"][1])


def persistence_policy(k, ctx):
    return (ctx["last"][0] + k * ctx["roll_std"][0], ctx["last"][1] + k * ctx["roll_std"][1])


def sweep_all(ctx):
    rows = []
    for b in np.linspace(0, 3, 61):
        rows.append((FAMILY_ORDER[0], f"b={b:.2f}", *evaluate(*forecast_policy(b, b, ctx), ctx)))
    for k in np.linspace(0, 15, 76):
        rows.append((FAMILY_ORDER[1], f"k={k:.1f}", *evaluate(*reactive_policy(k, ctx), ctx)))
        rows.append((FAMILY_ORDER[2], f"k={k:.1f}", *evaluate(*persistence_policy(k, ctx), ctx)))
    for q, (cp, mp) in ctx["static"].items():
        rows.append((FAMILY_ORDER[3], f"P{100*q:g}", *evaluate(cp, mp, ctx)))
    return pd.DataFrame(rows, columns=["family", "setting", "wastage", "sla_violation", "energy"])


# =========================================================================
# NSGA-II over (b_cpu, b_mem)
# =========================================================================
class ProvisioningProblem(Problem):
    def __init__(self, ctx):
        super().__init__(n_var=2, n_obj=3, n_constr=0, xl=np.zeros(2), xu=np.full(2, B_MAX))
        self.ctx = ctx

    def _evaluate(self, X, out, *args, **kwargs):
        out["F"] = np.array([evaluate(*forecast_policy(x[0], x[1], self.ctx), self.ctx) for x in X])


def run_nsga2(ctx):
    algo = NSGA2(pop_size=POP_SIZE, sampling=FloatRandomSampling(),
                 crossover=SBX(prob=0.9, eta=15), mutation=PM(eta=20))
    res = minimize(ProvisioningProblem(ctx), algo, ("n_gen", N_GEN), seed=SEED, verbose=False)
    front = pd.DataFrame(res.X, columns=["b_cpu", "b_mem"])
    front[["wastage", "sla_violation", "energy"]] = res.F
    return front.sort_values("sla_violation").reset_index(drop=True)


def knee_index(front):
    F = front[["wastage", "sla_violation", "energy"]].to_numpy()
    Fn = (F - F.min(0)) / (F.max(0) - F.min(0) + 1e-12)
    return int(np.argmin(np.linalg.norm(Fn, axis=1)))


# =========================================================================
# Matched-violation comparison (the fair comparison)
# =========================================================================
def matched_table(points, front):
    rows = []
    allp = pd.concat([points, front.assign(family="NSGA-II front (b_cpu, b_mem)", setting="front")[
        ["family", "setting", "wastage", "sla_violation", "energy"]]], ignore_index=True)
    for budget in SLA_BUDGETS:
        for fam, g in allp.groupby("family", sort=False):
            ok = g[g["sla_violation"] <= budget]
            if len(ok):
                best = ok.loc[ok["wastage"].idxmin()]
                rows.append({"sla_budget": budget, "family": fam, "setting": best["setting"],
                             "wastage": best["wastage"], "sla_violation": best["sla_violation"],
                             "energy": best["energy"]})
            else:
                rows.append({"sla_budget": budget, "family": fam, "setting": "(budget not reachable)",
                             "wastage": np.nan, "sla_violation": np.nan, "energy": np.nan})
    return pd.DataFrame(rows)


# =========================================================================
# Figures
# =========================================================================
def make_figures(points, front, knee, matched):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(front["wastage"], front["sla_violation"], front["energy"], c=front["energy"], cmap="viridis", s=40)
    ax.set_xlabel("Wastage"); ax.set_ylabel("SLA violation rate"); ax.set_zlabel("Energy")
    ax.set_title("NSGA-II Pareto front (forecast-based provisioning)")
    plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/pareto_front_3d.png", dpi=130); plt.close()

    fig, ax = plt.subplots(figsize=(9, 6.5))
    styles = {FAMILY_ORDER[0]: ("tab:blue", "o-"), FAMILY_ORDER[1]: ("tab:orange", "s--"),
              FAMILY_ORDER[2]: ("tab:green", "^--"), FAMILY_ORDER[3]: ("tab:red", "D:")}
    for fam in FAMILY_ORDER:
        g = points[points["family"] == fam].sort_values("wastage")
        col, st = styles[fam]
        ax.plot(g["wastage"], g["sla_violation"], st, color=col, ms=4, lw=1.3, label=fam)
    ax.scatter(front["wastage"], front["sla_violation"], marker="*", s=70, color="black", zorder=5,
               label="NSGA-II Pareto front (b_cpu, b_mem)")
    k = front.iloc[knee]
    ax.scatter([k["wastage"]], [k["sla_violation"]], marker="X", s=160, color="gold", edgecolor="black",
               zorder=6, label="NSGA-II knee point")
    for b in SLA_BUDGETS:
        ax.axhline(b, color="gray", lw=0.6, ls=":")
    ax.set_xlabel("Wastage (mean over-provisioning, scaled units)  -- lower is better")
    ax.set_ylabel("SLA violation rate  -- lower is better")
    ax.set_ylim(0, 0.4); ax.legend(fontsize=8)
    ax.set_title("Operating curves: wastage vs SLA violations (same test windows)")
    plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/pareto_front_wastage_vs_sla.png", dpi=130); plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fams = list(matched["family"].unique())
    width = 0.8 / len(fams)
    for j, fam in enumerate(fams):
        g = matched[matched["family"] == fam].set_index("sla_budget").reindex(SLA_BUDGETS)
        xs = np.arange(len(SLA_BUDGETS)) + j * width
        axes[0].bar(xs, g["wastage"].to_numpy(), width, label=fam)
        axes[1].bar(xs, g["energy"].to_numpy(), width, label=fam)
    for ax, t in zip(axes, ["Wastage at equal SLA-violation budget (lower is better)",
                            "Energy at equal SLA-violation budget (lower is better)"]):
        ax.set_xticks(np.arange(len(SLA_BUDGETS)) + width * (len(fams) - 1) / 2)
        ax.set_xticklabels([f"<= {int(b*100)}% violations" for b in SLA_BUDGETS])
        ax.set_title(t, fontsize=10)
    axes[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/scheduler_baseline_comparison.png", dpi=130); plt.close()


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ctx = build_context()
    points = sweep_all(ctx)
    front = run_nsga2(ctx)
    knee = knee_index(front)
    matched = matched_table(points, front)

    points.to_csv(f"{RESULTS_DIR}/scheduler_operating_points.csv", index=False)
    front.to_csv(f"{RESULTS_DIR}/scheduler_pareto.csv", index=False)
    matched.to_csv(f"{RESULTS_DIR}/scheduler_matched_sla.csv", index=False)

    named = [("Forecast mean (b=0)", evaluate(*forecast_policy(0, 0, ctx), ctx)),
             ("Forecast + 50% of 95% margin (b=0.5)", evaluate(*forecast_policy(.5, .5, ctx), ctx)),
             ("Forecast at calibrated 95% bound (b=1)", evaluate(*forecast_policy(1, 1, ctx), ctx)),
             ("NSGA-II knee point", tuple(front.iloc[knee][["wastage", "sla_violation", "energy"]])),
             ("Static per-VM P95 (train)", evaluate(*ctx["static"][0.95], ctx)),
             ("Static per-VM max (train)", evaluate(*ctx["static"][1.0], ctx)),
             ("Reactive mean + 3*std", evaluate(*reactive_policy(3, ctx), ctx)),
             ("Persistence + 3*std", evaluate(*persistence_policy(3, ctx), ctx))]
    summary = pd.DataFrame([{"policy": n, "wastage": w, "sla_violation": v, "energy": e} for n, (w, v, e) in named])
    summary.to_csv(f"{RESULTS_DIR}/scheduler_summary.csv", index=False)

    make_figures(points, front, knee, matched)
    pd.set_option("display.width", 200)
    print("\n=== Named policies ===");  print(summary.round(5).to_string(index=False))
    print("\n=== Best wastage at equal SLA-violation budget ===")
    print(matched.round(5).to_string(index=False))
    print(f"\nSaved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()