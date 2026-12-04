"""
aggregate_seeds.py
====================
Collects the per-seed result folders (results_s42, results_s43, ...) into the
tables the paper needs. Run after run_all.sh (or after any subset of it).

    python aggregate_seeds.py
    TAGS=s42,s43,s44 HORIZONS=6,12 python aggregate_seeds.py

Outputs (folder seed_summary/):
    seeds_summary.csv        mean and sd over seeds of R2 / MAE ratio / RMSE ratio, per model and target
    seeds_paired_vs_ours.csv per-seed paired R2 difference (ours - model), mean and sd over seeds
    scheduler_matched_sla_mean.csv   scheduler comparison at equal SLA budgets, mean and sd over seeds
    horizon_summary.csv      accuracy vs forecast horizon (first tag only)
"""

import os
import numpy as np
import pandas as pd

TAGS = [t for t in os.environ.get("TAGS", "s42,s43,s44").split(",") if t]
HORIZONS = [h for h in os.environ.get("HORIZONS", "6,12").split(",") if h]
OUT = "seed_summary"
os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


def read(tag, name):
    f = f"results_{tag}/{name}"
    return pd.read_csv(f) if os.path.exists(f) else None


def main():
    # ---------------------------------------------------- 1. seeds: accuracy
    frames = []
    for t in TAGS:
        d = read(t, "final_comparison.csv")
        if d is None:
            print(f"[skip] results_{t}/final_comparison.csv not found")
            continue
        d["seed_tag"] = t
        frames.append(d)
    if frames:
        allr = pd.concat(frames, ignore_index=True)
        n_seeds = allr["seed_tag"].nunique()
        cols = ["R2", "MAE_rel_to_persistence", "RMSE_rel_to_persistence"]
        agg = allr.groupby(["model", "target"])[cols].agg(["mean", "std"])
        agg.columns = [f"{a}_{b}" for a, b in agg.columns]
        agg["n_seeds"] = allr.groupby(["model", "target"])["seed_tag"].nunique()
        agg = agg.reset_index()
        agg.to_csv(f"{OUT}/seeds_summary.csv", index=False)
        print(f"\n=== R2, mean +/- sd over {n_seeds} seed(s) ===")
        piv = agg.pivot(index="model", columns="target", values="R2_mean")
        sd = agg.pivot(index="model", columns="target", values="R2_std")
        show = piv.copy().astype(object)
        for c in piv.columns:
            show[c] = [f"{m:.4f} +/- {s:.4f}" if pd.notna(s) else f"{m:.4f}" for m, s in zip(piv[c], sd[c])]
        print(show.to_string())

        # paired per-seed differences (ours - model)
        ours = allr[allr.model.str.startswith("Attention-BiLSTM")].set_index(["seed_tag", "target"])["R2"]
        prow = []
        for model, g in allr.groupby("model"):
            if model.startswith("Attention-BiLSTM"):
                continue
            gi = g.set_index(["seed_tag", "target"])["R2"]
            diff = (ours - gi).dropna()
            for tgt, dd in diff.groupby(level="target"):
                prow.append({"versus": model, "target": tgt, "n_seeds": len(dd),
                             "R2_diff_mean": dd.mean(), "R2_diff_sd": dd.std() if len(dd) > 1 else np.nan,
                             "ours_better_in_all_seeds": bool((dd > 0).all())})
        pr = pd.DataFrame(prow)
        pr.to_csv(f"{OUT}/seeds_paired_vs_ours.csv", index=False)
        print("\n=== Paired R2 difference, ours - model, over seeds ===")
        print(pr.round(4).to_string(index=False))

    # ------------------------------------------------ 2. seeds: scheduler
    sf = []
    for t in TAGS:
        d = read(t, "scheduler_matched_sla.csv")
        if d is not None:
            d["seed_tag"] = t
            sf.append(d)
    if sf:
        s = pd.concat(sf, ignore_index=True)
        g = s.groupby(["sla_budget", "family"], sort=False)[["wastage", "sla_violation", "energy"]].agg(["mean", "std"])
        g.columns = [f"{a}_{b}" for a, b in g.columns]
        g = g.reset_index()
        g.to_csv(f"{OUT}/scheduler_matched_sla_mean.csv", index=False)
        print(f"\n=== Scheduler at equal SLA budget, mean/sd over {s.seed_tag.nunique()} seed(s) ===")
        print(g.round(5).to_string(index=False))

    # ------------------------------------------------------ 3. horizons
    hrows = []
    first = TAGS[0]
    for h in ["1"] + HORIZONS:
        folder = f"results_{first}" if h == "1" else f"results_{first}_h{h}"
        f = f"{folder}/final_comparison.csv"
        if not os.path.exists(f):
            print(f"[skip] {f} not found")
            continue
        d = pd.read_csv(f)
        d.insert(0, "horizon_steps", int(h))
        d.insert(1, "horizon_minutes", int(h) * 5)
        hrows.append(d)
    if hrows:
        hs = pd.concat(hrows, ignore_index=True)
        keep = ["horizon_steps", "horizon_minutes", "model", "target", "MAE", "RMSE", "R2",
                "MAE_rel_to_persistence", "RMSE_rel_to_persistence"]
        hs[keep].to_csv(f"{OUT}/horizon_summary.csv", index=False)
        print("\n=== R2 and MAE ratio vs forecast horizon ===")
        for tgt in hs["target"].unique():
            sub = hs[hs.target == tgt].pivot(index="model", columns="horizon_minutes", values="R2")
            print(f"\n{tgt}: R2 by horizon (minutes)")
            print(sub.round(4).to_string())
            sub = hs[hs.target == tgt].pivot(index="model", columns="horizon_minutes", values="MAE_rel_to_persistence")
            print(f"{tgt}: MAE / persistence MAE by horizon (minutes)")
            print(sub.round(3).to_string())

    print(f"\nSaved to {OUT}/")


if __name__ == "__main__":
    main()