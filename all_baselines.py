"""
all_baselines.py
==================
ONE script for every comparison model, replacing stronger_baselines.py and
comprehensive_baselines.py. Every LEARNED model shares the exact same
preprocessing (asinh scaling, train-only statistics), persistence-anchored
output, loss, optimizer, epochs and test windows as the main model, so the
comparison cannot be accused of handicapping the baselines.

Models
  Trivial        Naive Persistence, Moving Average
  Statistical    ARIMA(2,1,2), fit per machine (30-VM subset; see below)
  Tree ensembles Random Forest, Histogram Gradient Boosting
                 (window summary features, predict the change from the last value)
  Deep learning  MLP, Bidirectional GRU, Vanilla BiLSTM (last state only)
  Ablations      Attn-BiLSTM without skip connection  (full model = main checkpoint)

ARIMA is fit once per machine on train+val, then run over the test period with
parameters FIXED (one-step-ahead predictions, no test-set fitting). It is
evaluated on a random subset of machines, so it gets its own comparison
(ours and persistence scored on the identical windows).

Run after train_forecaster.py. Resumable: finished models are saved to
results/baseline_<name>.csv and skipped next time (FORCE=1 to redo).
    python all_baselines.py                      # everything
    ONLY=trees,arima python all_baselines.py     # a subset
    ONLY=merge python all_baselines.py           # just rebuild tables/figures
    SMOKE=1 python all_baselines.py              # quick end-to-end check

Outputs: final_comparison.csv/.png, significance_vs_ours.csv,
         arima_subset_comparison.csv/.png, baseline_<name>.csv, preds_<name>.npy
"""

import os
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from train_forecaster import (
    SlidingWindowDataset, AttentionBiLSTM, fit, load_model, mc_dropout_predict,
    compute_metrics, eval_indices, count_params,
    FEATURE_COLS, TARGET_COLS, TARGET_FEAT_IDX, SEQ_LEN, HIDDEN_DIM, DROPOUT,
    LSTM_LAYERS, DATA_PATH, RESULTS_DIR, EVAL_N, EPOCHS, SAMPLES_PER_EPOCH,
    DEVICE, SMOKE, SEED, Y_MAX_RAW,
)

BASE_EPOCHS = int(os.environ.get("BASELINE_EPOCHS", EPOCHS))
TREE_TRAIN_N = 3_000 if SMOKE else 100_000
ARIMA_MACHINES = 3 if SMOKE else 30
ARIMA_ORDER = (2, 1, 2)
N_BOOT = 100 if SMOKE else 500
ONLY = [s.strip() for s in os.environ.get("ONLY", "").split(",") if s.strip()]
FORCE = os.environ.get("FORCE", "0") == "1"


# =========================================================================
# Neural baselines: same preprocessing / persistence anchor / head as the
# main model; only the sequence encoder differs.
# =========================================================================
class GRUForecaster(AttentionBiLSTM):
    def __init__(self, n_layers=LSTM_LAYERS):
        super().__init__(n_features=len(FEATURE_COLS), hidden_dim=HIDDEN_DIM,
                         n_targets=len(TARGET_COLS), n_layers=n_layers, dropout=DROPOUT,
                         use_attn=False, use_skip=False)
        self.lstm = nn.GRU(len(FEATURE_COLS), HIDDEN_DIM, num_layers=n_layers,
                           batch_first=True, bidirectional=True,
                           dropout=DROPOUT if n_layers > 1 else 0.0)


class MLPForecaster(AttentionBiLSTM):
    def __init__(self):
        super().__init__(n_features=len(FEATURE_COLS), hidden_dim=HIDDEN_DIM,
                         n_targets=len(TARGET_COLS), n_layers=1, dropout=DROPOUT,
                         use_attn=False, use_skip=False)
        del self.lstm, self.fc1
        self.net = nn.Sequential(
            nn.Linear(SEQ_LEN * len(FEATURE_COLS), 128), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(128, HIDDEN_DIM), nn.ReLU())

    def forward_z(self, x):
        xt = torch.asinh(x / self.in_scale)
        xn = (xt - self.in_mu) / self.in_sd.clamp_min(1e-6)
        d = self.fc2(self.drop(self.net(xn.flatten(1))))
        anchor = torch.asinh(x[:, -1, :][:, self.tgt_idx] / self.t_scale)
        return anchor + d


def make_neural(name):
    if name == "vanilla_bilstm":
        return AttentionBiLSTM(len(FEATURE_COLS), HIDDEN_DIM, len(TARGET_COLS), LSTM_LAYERS,
                               DROPOUT, use_attn=False, use_skip=False)
    if name == "attn_no_skip":
        return AttentionBiLSTM(len(FEATURE_COLS), HIDDEN_DIM, len(TARGET_COLS), LSTM_LAYERS,
                               DROPOUT, use_attn=True, use_skip=False)
    if name == "bigru":
        return GRUForecaster()
    if name == "mlp":
        return MLPForecaster()
    raise ValueError(name)


NEURAL = {
    "vanilla_bilstm": "Vanilla BiLSTM (no attn, no skip)",
    "attn_no_skip": "Attn-BiLSTM, no skip (ablation)",
    "bigru": "BiGRU",
    "mlp": "MLP",
}


def run_neural(key, train_ds, val_ds, X, y):
    model = make_neural(key).to(DEVICE)
    model.set_stats(train_ds.F, train_ds.Y)
    n_par = count_params(model)
    print(f"\n=== {NEURAL[key]}  ({n_par:,} parameters) ===")
    fit(model, train_ds, val_ds, epochs=BASE_EPOCHS, tag=key)
    mean, _ = mc_dropout_predict(model, X)
    return mean, n_par


# =========================================================================
# Tree ensembles: window summary features, target = change from last value
# in asinh space (same target definition as the neural models).
# =========================================================================
def tree_features(X, in_scale):
    xt = np.arcsinh(X / in_scale[None, None, :])
    last12 = xt[:, -12:, :].reshape(len(X), -1)
    stats = np.concatenate([xt.mean(1), xt.std(1), xt.max(1), xt.min(1),
                            xt[:, -1, :] - xt[:, -2, :]], axis=1)
    return np.concatenate([last12, stats], axis=1).astype(np.float32)


def to_raw(z, t_scale):
    z = np.minimum(z, np.arcsinh(Y_MAX_RAW / t_scale))
    return np.clip(t_scale * np.sinh(z), 0.0, None)


def run_trees(which, train_ds, X_eval, ref):
    from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
    in_scale = ref.in_scale.cpu().numpy()
    t_scale = ref.t_scale.cpu().numpy()
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(train_ds), size=min(TREE_TRAIN_N, len(train_ds)), replace=False)
    Xtr, ytr = train_ds.get_batch(idx)
    anchor_tr = np.arcsinh(Xtr[:, -1, :][:, TARGET_FEAT_IDX] / t_scale)
    delta_tr = np.arcsinh(ytr / t_scale) - anchor_tr
    Ftr = tree_features(Xtr, in_scale)
    Fev = tree_features(X_eval, in_scale)
    anchor_ev = np.arcsinh(X_eval[:, -1, :][:, TARGET_FEAT_IDX] / t_scale)
    out = {}
    if "rf" in which:
        print("\n=== Random Forest ===")
        rf = RandomForestRegressor(n_estimators=20 if SMOKE else 150, max_depth=14,
                                   min_samples_leaf=5, max_features=0.33,
                                   n_jobs=-1, random_state=SEED).fit(Ftr, delta_tr)
        out["rf"] = to_raw(anchor_ev + rf.predict(Fev), t_scale)
    if "hgb" in which:
        print("\n=== Histogram Gradient Boosting ===")
        d = np.zeros((len(X_eval), delta_tr.shape[1]))
        for c in range(delta_tr.shape[1]):
            m = HistGradientBoostingRegressor(max_iter=30 if SMOKE else 300, learning_rate=0.08,
                                              max_depth=8, early_stopping=True,
                                              validation_fraction=0.1, random_state=SEED)
            d[:, c] = m.fit(Ftr, delta_tr[:, c]).predict(Fev)
        out["hgb"] = to_raw(anchor_ev + d, t_scale)
    return out


# =========================================================================
# ARIMA: fitted on train+val per machine/channel, then run over the test
# period with FIXED parameters (one-step-ahead, no test-set fitting).
# =========================================================================
def run_arima(df, test_ds, ours_model):
    from statsmodels.tsa.arima.model import ARIMA
    rng = np.random.default_rng(SEED)
    cand = [m for m in range(len(test_ds.machine_ids))
            if test_ds.bounds[m + 1] - test_ds.bounds[m] > 200]
    chosen = rng.choice(cand, size=min(ARIMA_MACHINES, len(cand)), replace=False)
    all_idx, all_pred, fails, fits = [], [], 0, 0
    for k, m in enumerate(chosen):
        g = df[df["machine_id"] == test_ds.machine_ids[m]].sort_values("timestamp")
        yfull = g[TARGET_COLS].to_numpy(np.float64) / 100.0
        n_hist = int(g["split"].isin(["train", "val"]).sum())
        a, b = test_ds.bounds[m], test_ds.bounds[m + 1]
        widx = np.arange(a, b)
        pos = test_ds.starts[widx] + test_ds.seq_len - test_ds.row_off[m]   # position inside test rows
        full_pos = n_hist + pos
        persist = test_ds.F[test_ds.starts[widx] + test_ds.seq_len - 1][:, TARGET_FEAT_IDX]
        pred = persist.copy()                       # fallback if a fit fails
        for c in range(len(TARGET_COLS)):
            s = max(float(yfull[:n_hist, c].std()), 1e-9)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = ARIMA(yfull[:n_hist, c] / s, order=ARIMA_ORDER).fit()
                    fitted = res.apply(yfull[:, c] / s).fittedvalues
                pred[:, c] = np.clip(np.asarray(fitted)[full_pos] * s, 0.0, None)
                fits += 1
            except Exception:
                fails += 1
        all_idx.append(widx)
        all_pred.append(pred)
        print(f"  ARIMA machine {k+1}/{len(chosen)} done")
    print(f"ARIMA: {fits} fits succeeded, {fails} fell back to persistence")
    idx = np.concatenate(all_idx)
    pred = np.concatenate(all_pred)
    X, y = test_ds.get_batch(idx)
    ours, _ = mc_dropout_predict(ours_model, X)
    persist = X[:, -1, :][:, TARGET_FEAT_IDX]
    rows = (compute_metrics(pred, y, f"ARIMA{ARIMA_ORDER}")
            + compute_metrics(persist, y, "Naive Persistence")
            + compute_metrics(ours, y, "Attention-BiLSTM (ours)"))
    sub = pd.DataFrame(rows)
    sub["n_windows"] = len(idx)
    sub["n_machines"] = len(chosen)
    sub["arima_fit_failures"] = fails
    sub.to_csv(f"{RESULTS_DIR}/arima_subset_comparison.csv", index=False)
    gap = pd.DataFrame(bootstrap_gap(y, ours, pred, test_ds.win_machine[idx]))
    gap.insert(0, "versus", f"ARIMA{ARIMA_ORDER}")
    gap.to_csv(f"{RESULTS_DIR}/arima_subset_significance.csv", index=False)
    print("\nOur advantage over ARIMA on this subset (machine-level bootstrap, 95% CI;"
          " a CI containing 0 means no reliable difference):")
    print(gap[["target", "R2_gain_mean", "R2_gain_CI95_low", "R2_gain_CI95_high"]].round(4).to_string(index=False))
    fig, ax = plt.subplots(figsize=(8, 5))
    sub.pivot(index="target", columns="model", values="R2").loc[TARGET_COLS].plot(kind="bar", ax=ax)
    ax.set_title(f"R2 on the ARIMA subset ({len(chosen)} VMs, {len(idx):,} windows)")
    ax.axhline(0, color="black", lw=0.8, ls=":")
    plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/arima_subset_comparison.png", dpi=130); plt.close()
    print(sub.drop(columns=["n_windows", "n_machines", "arima_fit_failures"]).to_string(index=False))


# =========================================================================
# Statistics: machine-level (cluster) bootstrap of the gap to our model
# =========================================================================
def bootstrap_gap(y, p_ours, p_other, groups, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    members = {g: np.where(groups == g)[0] for g in ug}
    out = []
    for c in range(y.shape[1]):
        d_r2, d_mae = [], []
        for _ in range(n_boot):
            ii = np.concatenate([members[g] for g in rng.choice(ug, size=len(ug), replace=True)])
            yy = y[ii, c]
            sst = np.sum((yy - yy.mean()) ** 2)
            if sst <= 0:
                continue
            r2 = lambda p: 1 - np.sum((yy - p[ii, c]) ** 2) / sst
            d_r2.append(r2(p_ours) - r2(p_other))
            d_mae.append(np.mean(np.abs(yy - p_other[ii, c])) - np.mean(np.abs(yy - p_ours[ii, c])))
        out.append({"target": TARGET_COLS[c],
                    "R2_gain_mean": float(np.mean(d_r2)),
                    "R2_gain_CI95_low": float(np.percentile(d_r2, 2.5)),
                    "R2_gain_CI95_high": float(np.percentile(d_r2, 97.5)),
                    "MAE_reduction_mean": float(np.mean(d_mae)),
                    "MAE_reduction_CI95_low": float(np.percentile(d_mae, 2.5)),
                    "MAE_reduction_CI95_high": float(np.percentile(d_mae, 97.5))})
    return out


# =========================================================================
# Merge everything into the final table / figure
# =========================================================================
def merge_and_report(test_ds, X, y, idx, ours_model):
    preds = {}
    mean, _ = mc_dropout_predict(ours_model, X)
    preds["Attention-BiLSTM (ours)"] = mean
    preds["Naive Persistence"] = X[:, -1, :][:, TARGET_FEAT_IDX]
    preds["Moving Average"] = X[:, :, TARGET_FEAT_IDX].mean(axis=1)
    names = {"rf": "Random Forest", "hgb": "Hist. Gradient Boosting", **NEURAL}
    params = {"Attention-BiLSTM (ours)": count_params(ours_model)}
    for key, label in names.items():
        f = f"{RESULTS_DIR}/preds_{key}.npy"
        if os.path.exists(f):
            preds[label] = np.load(f)
            pf = f"{RESULTS_DIR}/params_{key}.txt"
            if os.path.exists(pf):
                params[label] = int(open(pf).read())
    rows = []
    for label, p in preds.items():
        for r in compute_metrics(p, y, label):
            r["parameters"] = params.get(label, "")
            rows.append(r)
    final = pd.DataFrame(rows)
    final.to_csv(f"{RESULTS_DIR}/final_comparison.csv", index=False)
    print(f"\n=== FINAL COMPARISON ({len(idx):,} identical test windows) ===")
    print(final.drop(columns="parameters").to_string(index=False))

    # relative errors: 1.0 = Naive Persistence on the same windows (lower is better)
    pers = final[final.model == "Naive Persistence"].set_index("target")
    final["MAE_rel_to_persistence"] = final.apply(lambda r: r["MAE"] / pers.loc[r["target"], "MAE"], axis=1)
    final["RMSE_rel_to_persistence"] = final.apply(lambda r: r["RMSE"] / pers.loc[r["target"], "RMSE"], axis=1)
    final.to_csv(f"{RESULTS_DIR}/final_comparison.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    order = list(preds.keys())
    panels = [("MAE_rel_to_persistence", "MAE relative to Naive Persistence (1.0 = persistence, lower is better)"),
              ("RMSE_rel_to_persistence", "RMSE relative to Naive Persistence (1.0 = persistence, lower is better)"),
              ("R2", "R2 (higher is better)")]
    for ax, (metric, title) in zip(axes, panels):
        pv = final.pivot(index="target", columns="model", values=metric).loc[TARGET_COLS][order]
        pv.plot(kind="bar", ax=ax, width=0.85, legend=False)
        ax.set_title(title, fontsize=10)
        if metric == "R2":
            lo = float(np.nanmin(pv.values))
            ax.axhline(0, color="black", lw=0.8, ls=":")
            if lo < -0.2:
                ax.set_ylim(-0.2, 1.0)
                ax.set_title("R2 (higher is better; axis clipped at -0.2, exact values in CSV)", fontsize=10)
            else:
                ax.set_ylim(lo - 0.05, 1.0)
        else:
            ax.axhline(1.0, color="black", lw=1.0, ls="--")
            ax.set_ylim(0, min(3.0, float(np.nanmax(pv.values)) * 1.05))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9)
    plt.tight_layout(rect=[0, 0.1, 1, 1])
    plt.savefig(f"{RESULTS_DIR}/final_comparison.png", dpi=130); plt.close()

    groups = test_ds.win_machine[idx]
    sig = []
    for label, p in preds.items():
        if label == "Attention-BiLSTM (ours)":
            continue
        for r in bootstrap_gap(y, preds["Attention-BiLSTM (ours)"], p, groups):
            r["versus"] = label
            sig.append(r)
    sig = pd.DataFrame(sig)
    sig.to_csv(f"{RESULTS_DIR}/significance_vs_ours.csv", index=False)
    print("\n=== Our advantage over each model (machine-level bootstrap, 95% CI) ===")
    print("(a CI that excludes 0 means the gap is not explained by chance)")
    print(sig[["versus", "target", "R2_gain_mean", "R2_gain_CI95_low", "R2_gain_CI95_high"]]
          .to_string(index=False))


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    if SMOKE:
        keep = sorted(df["machine_id"].unique())[:30]
        df = df[df["machine_id"].isin(keep)]
    print("Building windows...")
    train_ds = SlidingWindowDataset(df[df["split"] == "train"], SEQ_LEN)
    val_ds = SlidingWindowDataset(df[df["split"] == "val"], SEQ_LEN)
    test_ds = SlidingWindowDataset(df[df["split"] == "test"], SEQ_LEN)
    idx = eval_indices(test_ds, EVAL_N)
    X, y = test_ds.get_batch(idx)
    ours = load_model()

    def wanted(name):
        if ONLY == ["merge"]:
            return False
        if not ONLY or name in ONLY:
            return True
        return name in ("rf", "hgb") and "trees" in ONLY

    def todo(name):
        return wanted(name) and (FORCE or not os.path.exists(f"{RESULTS_DIR}/preds_{name}.npy"))

    tree_todo = [n for n in ("rf", "hgb") if todo(n)]
    if tree_todo:
        for name, p in run_trees(tree_todo, train_ds, X, ours).items():
            np.save(f"{RESULTS_DIR}/preds_{name}.npy", p)
    for key in NEURAL:
        if todo(key):
            p, n_par = run_neural(key, train_ds, val_ds, X, y)
            np.save(f"{RESULTS_DIR}/preds_{key}.npy", p)
            open(f"{RESULTS_DIR}/params_{key}.txt", "w").write(str(n_par))
    if wanted("arima") and (FORCE or not os.path.exists(f"{RESULTS_DIR}/arima_subset_comparison.csv")):
        print("\n=== ARIMA (subset of machines) ===")
        run_arima(df, test_ds, ours)

    merge_and_report(test_ds, X, y, idx, ours)
    print(f"\nDone. See {RESULTS_DIR}/final_comparison.* and significance_vs_ours.csv")


if __name__ == "__main__":
    main()