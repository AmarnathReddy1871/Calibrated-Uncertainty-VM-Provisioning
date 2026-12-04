"""
train_forecaster.py  --  Run G
================================
Attention-BiLSTM forecaster with MC Dropout (Objective 1), rewritten to fix
the root cause found in Runs A-F: a SCALE problem, not a depth problem.

After MinMax scaling, mem_usage / net_rx are ~1e-4, so (a) the network barely
sees those inputs and (b) their squared errors are ~100x smaller than CPU's,
so the loss ignored them (net_rx drifted to a constant offset, R2 = -6).

Fixes in this version
  1. asinh(x / scale) transform per channel, for inputs AND targets
     (scale = median of the positive train values). All channels become O(1),
     zeros stay zero, spikes are compressed instead of dominating.
  2. The model predicts the CHANGE from the last observed value (zero-init
     output layer => starts as exactly Naive Persistence, no idle-period noise).
  3. Balanced Huber loss in the transformed space (replaces the spike-weighting
     hacks of Runs A-E; every channel counts equally).
  4. Best-validation checkpoint, gradient clipping, LR scheduling, early stop.
  5. Predictions clipped at >= 0 (usage cannot be negative).
  6. Post-hoc SPLIT-CONFORMAL calibration of the MC-Dropout intervals, fit
     per channel on the VALIDATION set (never the test set).
  7. Forecast figures use a busy VM (not the first, idle one) and overlay
     Naive Persistence.

Run
    python train_forecaster.py                      # full run, 2 BiLSTM layers
    LSTM_LAYERS=3 RUN_TAG=L3 python train_forecaster.py   # depth ablation
    SMOKE=1 python train_forecaster.py              # ~2-minute end-to-end check

Choose depth using VALIDATION metrics (val_metrics.csv), not test metrics.
"""

import os
import re
import time
from statistics import NormalDist

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# ----------------------------- CONFIG ---------------------------------
SMOKE = os.environ.get("SMOKE", "0") == "1"
RUN_TAG = os.environ.get("RUN_TAG", "")
_m = re.fullmatch(r"L(\d+)", RUN_TAG)
LSTM_LAYERS = int(os.environ.get("LSTM_LAYERS", _m.group(1) if _m else 2))
SUFFIX = f"_{RUN_TAG}" if RUN_TAG else ""
if SMOKE:                       # never touch the real checkpoint / results in smoke mode
    SUFFIX = "_smoke"

DATA_PATH = os.environ.get("DATA_PATH", "bitbrains_processed.csv")
MODEL_OUT = f"forecaster{SUFFIX}.pt"
RESULTS_DIR = f"results{SUFFIX}"
PLOT_OUT = f"{RESULTS_DIR}/forecast_results.png"

FEATURE_COLS = ["cpu_usage", "mem_usage", "disk_read", "disk_write", "net_rx", "net_tx"]
TARGET_COLS = ["cpu_usage", "mem_usage", "net_rx"]
TARGET_FEAT_IDX = [FEATURE_COLS.index(c) for c in TARGET_COLS]

SEQ_LEN = 48                 # 48 x 5 min = 4 hours
HIDDEN_DIM = 64
DROPOUT = 0.15
BATCH_SIZE = 256
EPOCHS = 2 if SMOKE else int(os.environ.get("EPOCHS", 20))
SAMPLES_PER_EPOCH = 20_000 if SMOKE else int(os.environ.get("SAMPLES_PER_EPOCH", 2_000_000))
PATIENCE = 5
LR = 1e-3
GRAD_CLIP = 1.0
MC_SAMPLES = 5 if SMOKE else 30
VAL_LOSS_N = 2_000 if SMOKE else 200_000
EVAL_N = 2_000 if SMOKE else 20_000
Y_MAX_RAW = 2.0              # physical cap for predictions (scaled units)
SEED = int(os.environ.get("SEED",42))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CONF_LEVELS = np.linspace(0.01, 0.99, 99)

# kept for backward compatibility with the other scripts
DROPOUT_RATE = DROPOUT


# =========================================================================
# Dataset: vectorised sliding windows (never cross a machine or split
# boundary, and never span a timestamp gap)
# =========================================================================
class SlidingWindowDataset:
    def __init__(self, df: pd.DataFrame, seq_len: int):
        self.seq_len = seq_len
        feats, targs, starts, wmach = [], [], [], []
        self.machine_ids = []
        self.row_off = []          # first row of each machine inside self.F / self.Y
        offset, dropped, total, step = 0, 0, 0, None

        for mid, g in df.groupby("machine_id", sort=True):
            n = len(g)
            if n <= seq_len:
                continue
            g = g.sort_values("timestamp")
            Fm = g[FEATURE_COLS].to_numpy(np.float32) / 100.0
            Ym = g[TARGET_COLS].to_numpy(np.float32) / 100.0
            t = g["timestamp"].to_numpy().astype("datetime64[ns]").astype("int64")
            if step is None:                       # unit-agnostic sampling step
                d = np.diff(t)
                step = float(np.median(d[d > 0])) if (d > 0).any() else 1.0
            i = np.arange(n - seq_len)
            span = t[i + seq_len] - t[i]
            ok = np.abs(span - seq_len * step) <= 0.5 * step   # no gaps in window
            valid = i[ok]
            dropped += len(i) - len(valid)
            total += len(i)
            starts.append(offset + valid)
            wmach.append(np.full(len(valid), len(self.machine_ids), dtype=np.int32))
            self.machine_ids.append(mid)
            self.row_off.append(offset)
            feats.append(Fm)
            targs.append(Ym)
            offset += n

        self.F = np.concatenate(feats)
        self.Y = np.concatenate(targs)
        self.starts = np.concatenate(starts).astype(np.int64)
        self.win_machine = np.concatenate(wmach)
        self.bounds = np.searchsorted(self.win_machine, np.arange(len(self.machine_ids) + 1))
        self._ar = np.arange(seq_len)
        print(f"  {len(self.starts):,} windows across {len(self.machine_ids)} machines "
              f"({dropped:,} dropped for timestamp gaps = {100*dropped/max(total,1):.2f}%)")
        if total and dropped / total > 0.05:
            print("  WARNING: >5% of windows dropped for gaps -- check timestamps.")

    def __len__(self):
        return len(self.starts)

    def get_batch(self, idxs):
        s = self.starts[np.asarray(idxs)]
        X = self.F[s[:, None] + self._ar[None, :]]          # (B, T, F)
        y = self.Y[s + self.seq_len]                        # (B, C)
        return X, y

    def target_rows(self):
        return self.Y[self.starts + self.seq_len]

    def __getitem__(self, i):                               # compatibility
        X, y = self.get_batch(np.array([i]))
        return torch.from_numpy(X[0]), torch.from_numpy(y[0])


def eval_indices(ds, n):
    n = min(n, len(ds))
    return np.linspace(0, len(ds) - 1, n, dtype=int)


# =========================================================================
# Model
# =========================================================================
class AttentionBiLSTM(nn.Module):
    """
    BiLSTM + additive attention + last-step skip connection + MC Dropout.
    Works in asinh space and predicts the change from the last observation.
    `use_attn` / `use_skip` allow clean ablations (vanilla = both False).
    """

    def __init__(self, n_features=6, hidden_dim=64, n_targets=3, n_layers=2,
                 dropout=0.15, use_attn=True, use_skip=True):
        super().__init__()
        self.use_attn, self.use_skip = use_attn, use_skip
        self.lstm = nn.LSTM(n_features, hidden_dim, num_layers=n_layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if n_layers > 1 else 0.0)
        if use_attn:
            self.attn = nn.Linear(2 * hidden_dim, 1)
        self.drop = nn.Dropout(dropout)
        in_dim = 4 * hidden_dim if (use_attn and use_skip) else 2 * hidden_dim
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, n_targets)
        nn.init.zeros_(self.fc2.weight)       # start exactly as Naive Persistence
        nn.init.zeros_(self.fc2.bias)

        self.register_buffer("in_scale", torch.ones(n_features))
        self.register_buffer("in_mu", torch.zeros(n_features))
        self.register_buffer("in_sd", torch.ones(n_features))
        self.register_buffer("t_scale", torch.ones(n_targets))
        self.register_buffer("conf_q", torch.zeros(n_targets, len(CONF_LEVELS)))
        self.register_buffer("tgt_idx", torch.tensor(TARGET_FEAT_IDX), persistent=False)

    # ---- statistics from the TRAIN split only (no leakage) ----
    def set_stats(self, Ftrain, Ytrain):
        def pos_median(a):
            p = a[a > 0]
            return max(float(np.median(p)), 1e-6) if len(p) else 1e-3
        in_scale = np.array([pos_median(Ftrain[:, j]) for j in range(Ftrain.shape[1])], np.float32)
        t_scale = np.array([pos_median(Ytrain[:, c]) for c in range(Ytrain.shape[1])], np.float32)
        xt = np.arcsinh(Ftrain / in_scale)
        self.in_scale.copy_(torch.from_numpy(in_scale))
        self.t_scale.copy_(torch.from_numpy(t_scale))
        self.in_mu.copy_(torch.from_numpy(xt.mean(0).astype(np.float32)))
        self.in_sd.copy_(torch.from_numpy(xt.std(0).astype(np.float32)))

    def forward_z(self, x):
        """Prediction in asinh space (used by the loss)."""
        xt = torch.asinh(x / self.in_scale)
        xn = (xt - self.in_mu) / self.in_sd.clamp_min(1e-6)
        out, _ = self.lstm(xn)
        last = out[:, -1, :]
        if self.use_attn:
            w = torch.softmax(self.attn(out), dim=1)
            ctx = (out * w).sum(dim=1)
            z = torch.cat([ctx, last], dim=1) if self.use_skip else ctx
        else:
            z = last
        d = self.fc2(self.drop(torch.relu(self.fc1(self.drop(z)))))
        anchor = torch.asinh(x[:, -1, :][:, self.tgt_idx] / self.t_scale)
        return anchor + d

    def forward(self, x):
        """Prediction in the original (0-1 scaled) units."""
        z = self.forward_z(x)
        z = torch.minimum(z, torch.asinh(Y_MAX_RAW / self.t_scale))
        return self.t_scale * torch.sinh(z)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def mc_dropout_predict(model, x, n_samples=MC_SAMPLES, chunk=4096):
    """K stochastic passes with dropout ON; returns (mean, std) in original units."""
    model.train()
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    means, stds = [], []
    for s in range(0, len(x), chunk):
        xb = x[s:s + chunk].to(DEVICE)
        preds = torch.stack([model(xb).clamp_min(0.0) for _ in range(n_samples)])
        means.append(preds.mean(0).cpu())
        stds.append(torch.std(preds, dim=0, unbiased=False).cpu())
    model.eval()
    return torch.cat(means).numpy(), torch.cat(stds).numpy()


# =========================================================================
# Training
# =========================================================================
def fit(model, train_ds, val_ds, epochs=EPOCHS, samples_per_epoch=SAMPLES_PER_EPOCH, tag="model"):
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=1)
    rng = np.random.default_rng(SEED)
    val_idx = eval_indices(val_ds, VAL_LOSS_N)
    hist = {"train": [], "val": [], "lr": []}
    best, best_state, bad = float("inf"), None, 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        n = min(samples_per_epoch, len(train_ds))
        perm = rng.permutation(len(train_ds))[:n]
        tot = torch.zeros((), device=DEVICE)
        for b in range(0, n, BATCH_SIZE):
            xb, yb = train_ds.get_batch(perm[b:b + BATCH_SIZE])
            xb = torch.from_numpy(xb).to(DEVICE)
            yb = torch.from_numpy(yb).to(DEVICE)
            zt = torch.asinh(yb / model.t_scale)
            loss = F.smooth_l1_loss(model.forward_z(xb), zt, beta=1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            tot += loss.detach() * len(xb)
        train_loss = tot.item() / n

        model.eval()
        vt = torch.zeros((), device=DEVICE)
        with torch.no_grad():
            for b in range(0, len(val_idx), 4096):
                xb, yb = val_ds.get_batch(val_idx[b:b + 4096])
                xb = torch.from_numpy(xb).to(DEVICE)
                yb = torch.from_numpy(yb).to(DEVICE)
                zt = torch.asinh(yb / model.t_scale)
                vt += F.smooth_l1_loss(model.forward_z(xb), zt, beta=1.0, reduction="sum") / zt.shape[1]
        val_loss = vt.item() / len(val_idx)
        sched.step(val_loss)

        hist["train"].append(train_loss)
        hist["val"].append(val_loss)
        hist["lr"].append(opt.param_groups[0]["lr"])
        flag = ""
        if val_loss < best - 1e-7:
            best, bad = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            flag = "  *best*"
        else:
            bad += 1
        print(f"[{tag}] epoch {epoch:2d}/{epochs}  train={train_loss:.5f}  val={val_loss:.5f}  "
              f"lr={opt.param_groups[0]['lr']:.1e}  {time.time()-t0:.0f}s{flag}")
        if bad >= PATIENCE:
            print(f"[{tag}] early stopping (no val improvement for {PATIENCE} epochs)")
            break

    model.load_state_dict(best_state)
    return hist


# =========================================================================
# Metrics + calibration
# =========================================================================
def compute_metrics(pred, true, name=""):
    rows = []
    for i, col in enumerate(TARGET_COLS):
        err = pred[:, i] - true[:, i]
        ss_tot = np.sum((true[:, i] - true[:, i].mean()) ** 2)
        rows.append({"model": name, "target": col,
                     "MAE": float(np.mean(np.abs(err))),
                     "RMSE": float(np.sqrt(np.mean(err ** 2))),
                     "R2": float(1 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else float("nan")})
    return rows


def fit_conformal(mean, std, y):
    """Empirical quantiles of |error|/sigma on VALIDATION data, per channel."""
    s = np.abs(y - mean) / np.maximum(std, 1e-8)
    return np.stack([np.quantile(s[:, c], CONF_LEVELS) for c in range(s.shape[1])]).astype(np.float32)


def calibrated_interval(model, mean, std, level=0.95):
    q = model.conf_q.cpu().numpy()
    if q.max() <= 0:                                  # not calibrated -> Gaussian
        qs = np.full(q.shape[0], NormalDist().inv_cdf(0.5 + level / 2))
    else:
        qs = np.array([np.interp(level, CONF_LEVELS, q[c]) for c in range(q.shape[0])])
    return np.clip(mean - qs * std, 0, None), mean + qs * std


def picp_curve(mean, std, y, levels, conf_q=None):
    """Observed coverage per level and channel -> (len(levels), C)."""
    out = np.zeros((len(levels), y.shape[1]))
    for li, p in enumerate(levels):
        for c in range(y.shape[1]):
            if conf_q is None:
                k = NormalDist().inv_cdf(0.5 + p / 2)
            else:
                k = np.interp(p, CONF_LEVELS, conf_q[c])
            out[li, c] = np.mean(np.abs(y[:, c] - mean[:, c]) <= k * std[:, c])
    return out


def load_model(path=MODEL_OUT):
    model = AttentionBiLSTM(n_features=len(FEATURE_COLS), hidden_dim=HIDDEN_DIM,
                            n_targets=len(TARGET_COLS), n_layers=LSTM_LAYERS,
                            dropout=DROPOUT).to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    return model


# =========================================================================
# Figures
# =========================================================================
def _activity(ds, model):
    ts = model.t_scale.cpu().numpy()
    Z = np.arcsinh(ds.target_rows() / ts)
    nm = len(ds.machine_ids)
    act = np.array([Z[ds.bounds[m]:ds.bounds[m + 1]].var(axis=0).sum()
                    if ds.bounds[m + 1] - ds.bounds[m] > 50 else -1.0 for m in range(nm)])
    return Z, act


def _pick_machine(act, quantile):
    order = np.argsort(act)
    valid = order[act[order] >= 0]
    return int(valid[int(quantile * (len(valid) - 1))])


def _best_segment(Z, a, b, length):
    L = min(length, b - a)
    Zm = Z[a:b]
    cs = np.vstack([np.zeros((1, Zm.shape[1])), np.cumsum(Zm, 0)])
    cs2 = np.vstack([np.zeros((1, Zm.shape[1])), np.cumsum(Zm ** 2, 0)])
    var = (cs2[L:] - cs2[:-L]) / L - ((cs[L:] - cs[:-L]) / L) ** 2
    start = int(np.argmax(var.sum(1)))
    return np.arange(a + start, a + start + L)


def _predict_segment(model, ds, idxs):
    X, y = ds.get_batch(idxs)
    mean, std = mc_dropout_predict(model, X)
    lo, hi = calibrated_interval(model, mean, std, 0.95)
    persist = X[:, -1, :][:, TARGET_FEAT_IDX]
    return y, mean, lo, hi, persist


def make_forecast_figures(model, ds, out_dir=RESULTS_DIR):
    os.makedirs(out_dir, exist_ok=True)
    Z, act = _activity(ds, model)
    colors = ["tab:blue", "tab:orange", "tab:green"]

    # 1) main figure: a busy VM (90th percentile of activity), most active 576 steps
    m = _pick_machine(act, 0.90)
    a, b = ds.bounds[m], ds.bounds[m + 1]
    idxs = _best_segment(Z, a, b, 576)
    y, mean, lo, hi, persist = _predict_segment(model, ds, idxs)
    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)
    for i, (ax, c) in enumerate(zip(axes, colors)):
        ax.plot(y[:, i], color="black", lw=1.1, label="Actual")
        ax.plot(mean[:, i], "--", color=c, lw=1.4, label="Predicted mean")
        ax.fill_between(range(len(y)), lo[:, i], hi[:, i], color=c, alpha=0.25,
                        label="95% calibrated interval")
        ax.set_ylabel(TARGET_COLS[i]); ax.legend(loc="upper right")
    axes[0].set_title(f"Forecast vs actual -- test split, VM {ds.machine_ids[m]} (busy VM)")
    axes[-1].set_xlabel("Time steps (5-min intervals)")
    plt.tight_layout(); plt.savefig(f"{out_dir}/forecast_results.png", dpi=130); plt.close()

    # 2) zoom: 144 steps, actual vs Naive Persistence vs ours
    idxs2 = _best_segment(Z, idxs[0], idxs[-1] + 1, 144)
    y2, mean2, _, _, persist2 = _predict_segment(model, ds, idxs2)
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(y2[:, i], color="black", lw=1.4, label="Actual")
        ax.plot(persist2[:, i], color="gray", lw=1.0, ls=":", label="Naive persistence")
        ax.plot(mean2[:, i], "--", color=colors[i], lw=1.6, label="Ours")
        ax.set_ylabel(TARGET_COLS[i]); ax.legend(loc="upper right")
    axes[0].set_title("12-hour zoom: actual vs naive persistence vs our model")
    axes[-1].set_xlabel("Time steps (5-min intervals)")
    plt.tight_layout(); plt.savefig(f"{out_dir}/forecast_vs_persistence.png", dpi=130); plt.close()

    # 3) three different VMs (median / high / very high activity)
    fig, axes = plt.subplots(3, 3, figsize=(17, 10))
    for r, q in enumerate([0.5, 0.75, 0.95]):
        m = _pick_machine(act, q)
        idx = _best_segment(Z, ds.bounds[m], ds.bounds[m + 1], 288)
        y, mean, lo, hi, _ = _predict_segment(model, ds, idx)
        for i in range(3):
            ax = axes[r, i]
            ax.plot(y[:, i], color="black", lw=1.0)
            ax.plot(mean[:, i], "--", color=colors[i], lw=1.2)
            ax.fill_between(range(len(y)), lo[:, i], hi[:, i], color=colors[i], alpha=0.25)
            ax.set_title(f"VM {ds.machine_ids[m]}: {TARGET_COLS[i]}", fontsize=10)
    plt.suptitle("Forecasts on three different VMs (black = actual, dashed = predicted, band = 95% interval)")
    plt.tight_layout(); plt.savefig(f"{out_dir}/forecast_multi_vm.png", dpi=130); plt.close()
    print(f"Saved forecast figures to {out_dir}/")


def plot_loss_curves(hist, out_dir=RESULTS_DIR):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(hist["train"], label="Train loss")
    ax.plot(hist["val"], label="Validation loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Huber loss (asinh space)")
    ax.set_title("Training / validation loss (best-val checkpoint restored)")
    ax2 = ax.twinx(); ax2.plot(hist["lr"], color="gray", ls=":", label="LR"); ax2.set_ylabel("learning rate")
    ax.legend(loc="upper right")
    plt.tight_layout(); plt.savefig(f"{out_dir}/loss_curves.png", dpi=130); plt.close()


# =========================================================================
# Main
# =========================================================================
def train():
    torch.manual_seed(SEED); np.random.seed(SEED)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"Device={DEVICE}  layers={LSTM_LAYERS}  smoke={SMOKE}  results -> {RESULTS_DIR}/")
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    if SMOKE:
        keep = sorted(df["machine_id"].unique())[:30]
        df = df[df["machine_id"].isin(keep)]

    print("Building windows...")
    train_ds = SlidingWindowDataset(df[df["split"] == "train"], SEQ_LEN)
    val_ds = SlidingWindowDataset(df[df["split"] == "val"], SEQ_LEN)
    test_ds = SlidingWindowDataset(df[df["split"] == "test"], SEQ_LEN)

    model = AttentionBiLSTM(n_features=len(FEATURE_COLS), hidden_dim=HIDDEN_DIM,
                            n_targets=len(TARGET_COLS), n_layers=LSTM_LAYERS,
                            dropout=DROPOUT).to(DEVICE)
    model.set_stats(train_ds.F, train_ds.Y)
    print(f"Trainable parameters: {count_params(model):,}")
    print("Target scales (median positive value):",
          dict(zip(TARGET_COLS, model.t_scale.cpu().numpy().round(7))))

    hist = fit(model, train_ds, val_ds, tag=f"L{LSTM_LAYERS}")
    plot_loss_curves(hist)

    # ---- post-hoc calibration on VALIDATION data ----
    vi = eval_indices(val_ds, EVAL_N)
    Xv, yv = val_ds.get_batch(vi)
    vmean, vstd = mc_dropout_predict(model, Xv)
    model.conf_q.copy_(torch.from_numpy(fit_conformal(vmean, vstd, yv)))
    torch.save(model.state_dict(), MODEL_OUT)
    print(f"Saved model: {MODEL_OUT}")

    # ---- metrics: validation (for model selection) and test (final report) ----
    pd.DataFrame(compute_metrics(vmean, yv, "val")).to_csv(f"{RESULTS_DIR}/val_metrics.csv", index=False)
    ti = eval_indices(test_ds, EVAL_N)
    Xt, yt = test_ds.get_batch(ti)
    tmean, tstd = mc_dropout_predict(model, Xt)
    tm = pd.DataFrame(compute_metrics(tmean, yt, "test")).drop(columns="model")
    tm.to_csv(f"{RESULTS_DIR}/test_metrics.csv", index=False)
    print("\n=== VALIDATION metrics (use these to choose depth) ===")
    print(pd.read_csv(f"{RESULTS_DIR}/val_metrics.csv").drop(columns="model").to_string(index=False))
    print("\n=== TEST metrics ===")
    print(tm.to_string(index=False))

    q = model.conf_q.cpu().numpy()
    levels = np.linspace(0.1, 0.99, 12)
    raw = picp_curve(tmean, tstd, yt, levels)
    cal = picp_curve(tmean, tstd, yt, levels, q)
    print(f"\nCalibration error (mean |coverage - nominal|, test): "
          f"raw={np.abs(raw - levels[:, None]).mean():.3f}  recalibrated={np.abs(cal - levels[:, None]).mean():.3f}")

    make_forecast_figures(model, test_ds)
    print("\nNext: python evaluate_and_compare.py")


if __name__ == "__main__":
    train()
# Horizon definition added for integration with scheduler.py
HORIZON = int(os.environ.get("HORIZON", 1))
