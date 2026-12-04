"""
evaluate_and_compare.py
=========================
Loads the trained forecaster and evaluates it on the TEST split against the
trivial baselines (Naive Persistence, Moving Average), all on the identical
set of test windows.

Outputs (in results/, or results_<RUN_TAG>/):
  baseline_comparison.csv / .png   MAE, RMSE, R2 (R2 axis clipped at -1; the
                                   CSV holds the exact values)
  pred_vs_actual_scatter.png       linear row + symlog row (shows idle vs spikes)
  uncertainty_calibration.png      per channel: raw MC-Dropout vs recalibrated
  calibration_metrics.csv          calibration error, 95% coverage, mean width
  forecast_results.png, forecast_vs_persistence.png, forecast_multi_vm.png

Run (after train_forecaster.py):
    python evaluate_and_compare.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from train_forecaster import (
    SlidingWindowDataset, load_model, mc_dropout_predict, compute_metrics,
    calibrated_interval, picp_curve, eval_indices, make_forecast_figures,
    TARGET_COLS, TARGET_FEAT_IDX, SEQ_LEN, DATA_PATH, RESULTS_DIR, EVAL_N,
)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    test_ds = SlidingWindowDataset(df[df["split"] == "test"], SEQ_LEN)

    idx = eval_indices(test_ds, EVAL_N)
    X, y = test_ds.get_batch(idx)
    model = load_model()
    mean, std = mc_dropout_predict(model, X)

    persist = X[:, -1, :][:, TARGET_FEAT_IDX]
    moving_avg = X[:, :, TARGET_FEAT_IDX].mean(axis=1)

    rows = (compute_metrics(mean, y, "Attention-BiLSTM (ours)")
            + compute_metrics(persist, y, "Naive Persistence")
            + compute_metrics(moving_avg, y, "Moving Average"))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(f"{RESULTS_DIR}/baseline_comparison.csv", index=False)
    print(f"Evaluated on {len(idx):,} identical test windows\n")
    print(metrics.to_string(index=False))

    # ---- bar chart ----
    fig, axes = plt.subplots(1, 3, figsize=(19, 5))
    for ax, metric in zip(axes, ["MAE", "RMSE", "R2"]):
        pivot = metrics.pivot(index="target", columns="model", values=metric).loc[TARGET_COLS]
        pivot.plot(kind="bar", ax=ax)
        ax.set_title(metric); ax.set_ylabel(metric)
        if metric == "R2":
            ax.axhline(0, color="black", lw=0.8, ls=":")
            if pivot.values.min() < -1:
                ax.set_ylim(-1, 1.05)
                ax.set_title("R2 (axis clipped at -1; exact values in CSV)")
    plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/baseline_comparison.png", dpi=130); plt.close()

    # ---- scatter: linear (top) and symlog (bottom) ----
    ts = model.t_scale.cpu().numpy()
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    for i, col in enumerate(TARGET_COLS):
        r2 = metrics[(metrics.model.str.startswith("Attention")) & (metrics.target == col)]["R2"].iloc[0]
        for r in range(2):
            ax = axes[r, i]
            ax.scatter(y[:, i], mean[:, i], s=4, alpha=0.3)
            lim = max(y[:, i].max(), mean[:, i].max()) * 1.02
            ax.plot([0, lim], [0, lim], "r--", lw=1)
            ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
            if r == 0:
                ax.set_title(f"{col}  (R2 = {r2:.3f})")
            else:
                ax.set_xscale("symlog", linthresh=float(ts[i]))
                ax.set_yscale("symlog", linthresh=float(ts[i]))
                ax.set_title(f"{col} (symlog axes: idle region visible)")
    plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/pred_vs_actual_scatter.png", dpi=130); plt.close()

    # ---- calibration, per channel: raw Gaussian vs recalibrated ----
    q = model.conf_q.cpu().numpy()
    levels = np.linspace(0.05, 0.99, 20)
    raw = picp_curve(mean, std, y, levels)
    cal = picp_curve(mean, std, y, levels, q)
    lo, hi = calibrated_interval(model, mean, std, 0.95)
    cal_rows = []
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for i, col in enumerate(TARGET_COLS):
        ax = axes[i]
        ax.plot(levels, raw[:, i], "o-", label="raw MC Dropout (Gaussian)")
        ax.plot(levels, cal[:, i], "s-", label="recalibrated (fit on validation)")
        ax.plot([0, 1], [0, 1], "k--", label="perfect")
        ax.set_title(col); ax.set_xlabel("Nominal confidence"); ax.set_ylabel("Observed coverage")
        ax.legend(fontsize=8)
        k95 = int(np.argmin(np.abs(levels - 0.95)))
        cal_rows.append({"target": col,
                         "ECE_raw": float(np.abs(raw[:, i] - levels).mean()),
                         "ECE_recalibrated": float(np.abs(cal[:, i] - levels).mean()),
                         "coverage95_raw": float(raw[k95, i]),
                         "coverage95_recalibrated": float(cal[k95, i]),
                         "mean_width95": float((hi[:, i] - lo[:, i]).mean())})
    plt.suptitle("MC Dropout uncertainty calibration (test set)")
    plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/uncertainty_calibration.png", dpi=130); plt.close()
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(f"{RESULTS_DIR}/calibration_metrics.csv", index=False)
    print("\n" + cal_df.to_string(index=False))

    make_forecast_figures(model, test_ds)
    print(f"\nAll outputs written to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()