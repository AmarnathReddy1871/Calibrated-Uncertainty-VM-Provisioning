"""
per_vm_analysis.py
====================
Answers three reviewer questions that the pooled metrics cannot:

  1. Per-VM accuracy : is the model better than Naive Persistence for the
                       TYPICAL VM, or only in pooled R2 (dominated by busy VMs)?
  2. Per-VM calibration : the conformal step is marginal; how much does the
                       observed 95% coverage vary ACROSS VMs?
  3. Spike windows   : how does the model do on the windows with the largest
                       ex-post change (the abrupt onsets), vs the rest?
                       (Diagnostic only: spike windows are defined with the
                       target, so they are not something a forecaster can
                       pick out in advance.)

Run after train_forecaster.py (same RUN_TAG / SEED / HORIZON env as training):
    RUN_TAG=s42 python per_vm_analysis.py
    PER_VM_N=500000 RUN_TAG=s42 python per_vm_analysis.py     # more windows per VM

Outputs (in results<suffix>/):
    per_vm_metrics.csv     one row per (VM, target)
    per_vm_summary.csv     distribution summary per target  <-- use in the paper
    spike_analysis.csv     spike vs non-spike windows       <-- use in the paper
    per_vm_calibration.png, per_vm_mae_ratio.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from train_forecaster import (
    SlidingWindowDataset, load_model, mc_dropout_predict, calibrated_interval,
    TARGET_COLS, TARGET_FEAT_IDX, SEQ_LEN, DATA_PATH, RESULTS_DIR,
)

N_WIN = int(os.environ.get("PER_VM_N", 300_000))            # evenly spaced test windows
MIN_WIN = int(os.environ.get("PER_VM_MIN_WINDOWS", 50))      # ignore VMs with fewer windows
SPIKE_Q = float(os.environ.get("SPIKE_QUANTILE", 0.95))      # top 5% |change| = spike


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    test_ds = SlidingWindowDataset(df[df["split"] == "test"], SEQ_LEN)
    n = min(N_WIN, len(test_ds))
    idx = np.linspace(0, len(test_ds) - 1, n, dtype=int)
    X, y = test_ds.get_batch(idx)
    print(f"Per-VM analysis on {n:,} evenly spaced test windows")

    model = load_model()
    mean, std = mc_dropout_predict(model, X)
    lo, hi = calibrated_interval(model, mean, std, 0.95)
    persist = X[:, -1, :][:, TARGET_FEAT_IDX]
    inside = (y >= lo) & (y <= hi)
    groups = test_ds.win_machine[idx]

    # ------------------------------------------------------------------ per VM
    order = np.argsort(groups, kind="stable")
    g_sorted = groups[order]
    uniq, start = np.unique(g_sorted, return_index=True)
    end = np.append(start[1:], len(g_sorted))
    rows = []
    for u, a, b in zip(uniq, start, end):
        if b - a < MIN_WIN:
            continue
        ii = order[a:b]
        for c, col in enumerate(TARGET_COLS):
            e_o, e_p = mean[ii, c] - y[ii, c], persist[ii, c] - y[ii, c]
            mae_o, mae_p = float(np.abs(e_o).mean()), float(np.abs(e_p).mean())
            rmse_o, rmse_p = float(np.sqrt((e_o ** 2).mean())), float(np.sqrt((e_p ** 2).mean()))
            rows.append({
                "machine_id": test_ds.machine_ids[u], "target": col, "n_windows": int(b - a),
                "MAE_ours": mae_o, "MAE_persistence": mae_p,
                "MAE_ratio": mae_o / mae_p if mae_p > 0 else np.nan,
                "RMSE_ratio": rmse_o / rmse_p if rmse_p > 0 else np.nan,
                "coverage95": float(inside[ii, c].mean()),
                "mean_width95": float((hi[ii, c] - lo[ii, c]).mean()),
                "mean_abs_actual": float(np.abs(y[ii, c]).mean()),
            })
    pv = pd.DataFrame(rows)
    pv.to_csv(f"{RESULTS_DIR}/per_vm_metrics.csv", index=False)

    summ = []
    for col in TARGET_COLS:
        g = pv[pv["target"] == col]
        r = g["MAE_ratio"].dropna()          # VMs where persistence is not exactly perfect
        cov = g["coverage95"]
        summ.append({
            "target": col, "n_vms": len(g), "n_vms_with_nonzero_persistence_error": len(r),
            "median_MAE_ratio": r.median(), "MAE_ratio_q25": r.quantile(0.25), "MAE_ratio_q75": r.quantile(0.75),
            "share_vms_beating_persistence_MAE": float((r < 1).mean()),
            "median_RMSE_ratio": g["RMSE_ratio"].dropna().median(),
            "coverage95_median": cov.median(), "coverage95_p10": cov.quantile(0.10),
            "coverage95_p90": cov.quantile(0.90),
            "share_vms_coverage_within_0.90_0.99": float(((cov >= 0.90) & (cov <= 0.99)).mean()),
            "share_vms_coverage_below_0.80": float((cov < 0.80).mean()),
        })
    summ = pd.DataFrame(summ)
    summ.to_csv(f"{RESULTS_DIR}/per_vm_summary.csv", index=False)

    # ------------------------------------------------------------- spike windows
    ts = model.t_scale.cpu().numpy()
    delta = np.abs(np.arcsinh(y / ts) - np.arcsinh(persist / ts))      # ex-post change, asinh space
    srows = []
    for c, col in enumerate(TARGET_COLS):
        thr = max(float(np.quantile(delta[:, c], SPIKE_Q)), 1e-9)
        spike = delta[:, c] >= thr
        for name, m in [(f"spike (top {100*(1-SPIKE_Q):.0f}% |change|)", spike), ("other windows", ~spike)]:
            if m.sum() == 0:
                continue
            mae_o = float(np.abs(mean[m, c] - y[m, c]).mean())
            mae_p = float(np.abs(persist[m, c] - y[m, c]).mean())
            srows.append({"target": col, "regime": name, "share_of_windows": float(m.mean()),
                          "MAE_ours": mae_o, "MAE_persistence": mae_p,
                          "MAE_ratio": mae_o / mae_p if mae_p > 0 else np.nan,
                          "coverage95": float(inside[m, c].mean())})
    sp = pd.DataFrame(srows)
    sp.to_csv(f"{RESULTS_DIR}/spike_analysis.csv", index=False)

    # ------------------------------------------------------------------ figures
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, TARGET_COLS):
        ax.hist(pv[pv.target == col]["coverage95"], bins=30, range=(0, 1), color="tab:blue", alpha=0.8)
        ax.axvline(0.95, color="black", ls="--", label="nominal 95%")
        ax.set_title(f"{col}: observed 95% coverage per VM"); ax.set_xlabel("coverage"); ax.set_ylabel("VMs")
        ax.legend()
    plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/per_vm_calibration.png", dpi=130); plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, TARGET_COLS):
        r = pv[pv.target == col]["MAE_ratio"].dropna().clip(0, 3)
        ax.hist(r, bins=40, range=(0, 3), color="tab:orange", alpha=0.85)
        ax.axvline(1.0, color="black", ls="--", label="= persistence")
        ax.set_title(f"{col}: per-VM MAE / persistence MAE"); ax.set_xlabel("ratio (clipped at 3)"); ax.set_ylabel("VMs")
        ax.legend()
    plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/per_vm_mae_ratio.png", dpi=130); plt.close()

    pd.set_option("display.width", 220)
    print("\n=== Per-VM summary ===")
    print(summ.round(4).T.to_string(header=False))
    print("\n=== Spike vs other windows ===")
    print(sp.round(6).to_string(index=False))
    print(f"\nSaved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()