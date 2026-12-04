"""
stronger_baselines.py
=======================
Adds five stronger baselines beyond Naive Persistence / Moving Average,
needed for a credible journal-level comparison. SVR was considered and
deliberately excluded: it scales poorly past tens of thousands of
training samples and tends to underperform tree ensembles on windowed
tabular regression of this kind -- Random Forest and Histogram Gradient
Boosting are both more scalable (train on much larger subsamples) and
stronger, fairer comparison points.

  1. ARIMA(2,1,2) -- classical statistical time-series baseline, fit
     independently per machine on that machine's own train+val history,
     forecasting one step at a time over its test split. Evaluated on a
     random subsample of machines (refitting per machine at every test
     step across all 1,250 machines is computationally prohibitive) --
     this subsampling must be stated explicitly in the paper.

  2. Random Forest -- classical ML ensemble baseline, trained on
     flattened window features.

  3. Histogram Gradient Boosting -- same performance class as XGBoost,
     no extra dependency required (ships with scikit-learn); a second,
     stronger classical ML comparison point beyond Random Forest.

  4. MLP (simple feedforward neural network) -- deep learning baseline
     with no recurrence/attention, to show the recurrent+attention
     architecture earns its added complexity.

  5. Vanilla LSTM (no attention, no skip connection) -- the SAME base
     recurrent architecture as the main model, but using only the final
     hidden state (the standard, simplest way to use an LSTM for
     sequence-to-one prediction). This is the most important baseline
     for your own argument: it isolates whether attention + the skip
     connection are actually doing something, not just "we used an
     LSTM."

Run AFTER train_forecaster.py (needs bitbrains_processed.csv and reuses
its windowing/scaling conventions).

Outputs: results/stronger_baselines.csv, results/stronger_baselines.png
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
import matplotlib.pyplot as plt
import os
import warnings

from train_forecaster import (
    SlidingWindowDataset, FEATURE_COLS, TARGET_COLS, SEQ_LEN,
    DATA_PATH, DEVICE, BATCH_SIZE,
)

os.makedirs("results", exist_ok=True)

MLP_TRAIN_SAMPLES = 20000     # MLP trained on a subsample for speed
TREE_TRAIN_SAMPLES = 100000   # tree ensembles scale better, larger subsample
N_EVAL = 5000
N_ARIMA_MACHINES = 20         # ARIMA is fit per-machine; sample for feasibility
SEED = 42

np.random.seed(SEED)
torch.manual_seed(SEED)


def compute_metrics(pred, true, name):
    rows = []
    for i, col in enumerate(TARGET_COLS):
        mae = np.mean(np.abs(pred[:, i] - true[:, i]))
        rmse = np.sqrt(np.mean((pred[:, i] - true[:, i]) ** 2))
        ss_res = np.sum((true[:, i] - pred[:, i]) ** 2)
        ss_tot = np.sum((true[:, i] - true[:, i].mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        rows.append({"model": name, "target": col, "MAE": mae, "RMSE": rmse, "R2": r2})
    return rows


# =========================================================================
# Vanilla LSTM: same base recurrence, but NO attention, NO skip connection
# -- uses only the final hidden state, the textbook-standard approach.
# =========================================================================
class VanillaBiLSTM(nn.Module):
    def __init__(self, n_features, hidden_dim, n_targets, n_layers=2, dropout=0.15):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features, hidden_size=hidden_dim, num_layers=n_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets),
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_step = lstm_out[:, -1, :]        # ONLY the final hidden state
        last_step = self.dropout(last_step)
        return self.head(last_step)


def train_vanilla_lstm(train_ds, val_ds, epochs=10, lr=1e-3):
    model = VanillaBiLSTM(len(FEATURE_COLS), 64, len(TARGET_COLS)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
        print(f"  [Vanilla LSTM] epoch {epoch}/{epochs}  loss={total/len(train_ds):.5f}")

    return model


def flatten_windows(ds, n_samples=None, seed=SEED):
    """Flatten (T, F) windows to 1D feature vectors for SVR/MLP."""
    n = len(ds) if n_samples is None else min(n_samples, len(ds))
    rng = np.random.default_rng(seed)
    idxs = rng.choice(len(ds), size=n, replace=False) if n_samples else np.arange(n)
    xs, ys = [], []
    for i in idxs:
        x, y = ds[i]
        xs.append(x.numpy().flatten())
        ys.append(y.numpy())
    return np.stack(xs), np.stack(ys)


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    train_ds = SlidingWindowDataset(df[df["split"] == "train"], SEQ_LEN)
    val_ds = SlidingWindowDataset(df[df["split"] == "val"], SEQ_LEN)
    test_ds = SlidingWindowDataset(df[df["split"] == "test"], SEQ_LEN)

    n_eval = min(N_EVAL, len(test_ds))
    test_idxs = np.linspace(0, len(test_ds) - 1, n_eval, dtype=int)
    X_test_flat, y_test = flatten_windows_subset(test_ds, test_idxs)

    all_rows = []

    # --- MLP (feedforward NN, trained on a subsample) ---
    print("Training MLP...")
    X_train_flat, y_train = flatten_windows(train_ds, n_samples=MLP_TRAIN_SAMPLES)
    mlp = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=300, random_state=SEED)
    mlp.fit(X_train_flat, y_train)
    mlp_preds = mlp.predict(X_test_flat)
    all_rows += compute_metrics(mlp_preds, y_test, "MLP (128,64)")

    # --- Random Forest (larger subsample -- scales better than SVR) ---
    print("Training Random Forest...")
    X_train_tree, y_train_tree = flatten_windows(train_ds, n_samples=TREE_TRAIN_SAMPLES)
    rf = RandomForestRegressor(n_estimators=200, max_depth=12, n_jobs=-1, random_state=SEED)
    rf.fit(X_train_tree, y_train_tree)
    rf_preds = rf.predict(X_test_flat)
    all_rows += compute_metrics(rf_preds, y_test, "Random Forest (200 trees)")

    # --- Histogram Gradient Boosting (same performance class as XGBoost,
    #     no extra dependency needed) ---
    print("Training Histogram Gradient Boosting...")
    hgb_preds = np.zeros((n_eval, len(TARGET_COLS)))
    for i, col in enumerate(TARGET_COLS):
        hgb = HistGradientBoostingRegressor(max_iter=200, max_depth=8, random_state=SEED)
        hgb.fit(X_train_tree, y_train_tree[:, i])
        hgb_preds[:, i] = hgb.predict(X_test_flat)
        print(f"  HistGBR fit for {col}")
    all_rows += compute_metrics(hgb_preds, y_test, "HistGradientBoosting")

    # --- ARIMA (classical statistical baseline, fit per-VM on a sample of
    #     machines -- fitting per-VM on all 1,250 machines is not feasible;
    #     sampling a representative subset and averaging is standard
    #     practice for large-panel time series evaluation) ---
    print(f"Fitting ARIMA on {N_ARIMA_MACHINES} sampled machines...")
    arima_rows = run_arima_baseline(df, n_machines=N_ARIMA_MACHINES, order=(2, 1, 2), seed=SEED)
    all_rows += arima_rows

    # --- Vanilla LSTM (full training set, no attention/skip) ---
    print("Training Vanilla LSTM...")
    vanilla_model = train_vanilla_lstm(train_ds, val_ds, epochs=10)
    vanilla_model.eval()
    X_test_seq = torch.stack([test_ds[i][0] for i in test_idxs]).to(DEVICE)
    with torch.no_grad():
        vanilla_preds = vanilla_model(X_test_seq).cpu().numpy()
    all_rows += compute_metrics(vanilla_preds, y_test, "Vanilla LSTM (no attn/skip)")

    metrics_df = pd.DataFrame(all_rows)
    metrics_df.to_csv("results/stronger_baselines.csv", index=False)
    print("\n" + metrics_df.to_string(index=False))

    # --- Bar chart ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, metric in zip(axes, ["MAE", "RMSE", "R2"]):
        pivot = metrics_df.pivot(index="target", columns="model", values=metric)
        pivot.plot(kind="bar", ax=ax)
        ax.set_title(metric)
        if metric == "R2":
            ax.axhline(0, color="black", linewidth=0.8, linestyle=":")
    plt.tight_layout()
    plt.savefig("results/stronger_baselines.png", dpi=120)
    print("Saved: results/stronger_baselines.png")


def run_arima_baseline(df, n_machines=N_ARIMA_MACHINES, order=(2, 1, 1), seed=SEED):
    """
    Fits a separate ARIMA(p,d,q) model per sampled machine on that
    machine's train+val history, then does one-step-ahead forecasting
    across its test split. Metrics are pooled across all sampled
    machines. This mirrors standard practice for large-panel time
    series benchmarks (e.g. M-competition style per-series evaluation).
    """
    try:
        from statsmodels.tsa.arima.model import ARIMA
    except ImportError:
        print("  statsmodels not installed -- skipping ARIMA. "
              "Run: pip install statsmodels")
        return []

    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(seed)
    test_machines = df[df["split"] == "test"]["machine_id"].unique()
    sampled = rng.choice(test_machines, size=min(n_machines, len(test_machines)),
                          replace=False)

    all_true = {c: [] for c in TARGET_COLS}
    all_pred = {c: [] for c in TARGET_COLS}

    for mid in sampled:
        m_df = df[df["machine_id"] == mid].sort_values("timestamp")
        train_hist = m_df[m_df["split"].isin(["train", "val"])]
        test_part = m_df[m_df["split"] == "test"]
        if len(train_hist) < 50 or len(test_part) < 10:
            continue

        for col in TARGET_COLS:
            try:
                history = list(train_hist[col].values)
                preds = []
                # Re-fitting every step is expensive; refit periodically instead
                model_fit = ARIMA(history, order=order).fit()
                for i, actual in enumerate(test_part[col].values):
                    if i % 20 == 0 and i > 0:
                        model_fit = ARIMA(history, order=order).fit()
                    fc = model_fit.forecast(steps=1)[0]
                    preds.append(fc)
                    history.append(actual)
                all_true[col].extend(test_part[col].values[:len(preds)])
                all_pred[col].extend(preds)
            except Exception as e:
                print(f"  ARIMA failed for machine {mid}, target {col}: {e}")
                continue

    rows = []
    for col in TARGET_COLS:
        if len(all_true[col]) == 0:
            continue
        true_arr = np.array(all_true[col])
        pred_arr = np.array(all_pred[col])
        mae = np.mean(np.abs(pred_arr - true_arr))
        rmse = np.sqrt(np.mean((pred_arr - true_arr) ** 2))
        ss_res = np.sum((true_arr - pred_arr) ** 2)
        ss_tot = np.sum((true_arr - true_arr.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        rows.append({"model": f"ARIMA{order} (n={n_machines} VMs)", "target": col,
                      "MAE": mae, "RMSE": rmse, "R2": r2})
    return rows


def flatten_windows_subset(ds, idxs):
    xs, ys = [], []
    for i in idxs:
        x, y = ds[i]
        xs.append(x.numpy().flatten())
        ys.append(y.numpy())
    return np.stack(xs), np.stack(ys)


if __name__ == "__main__":
    main()