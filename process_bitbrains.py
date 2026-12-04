"""
process_bitbrains.py
=====================
Builds the final training-ready dataset from the raw BitBrains fastStorage
archive. Single-source (BitBrains only) -- see conversation for rationale.

Input : fastStorage.zip (1,250 per-VM CSVs, real timestamps + real machine IDs)
Output: bitbrains_processed.csv  (one row per machine per 5-min interval)

Run:
    python process_bitbrains.py
"""

import io
import re
import zipfile
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# ----------------------------- CONFIG ---------------------------------
ZIP_PATH = "fastStorage.zip"
OUT_PATH = "bitbrains_processed.csv"

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15          # test = remaining 0.15
K1_ENERGY, K2_ENERGY = 0.5, 0.3
# ------------------------------------------------------------------------

RENAME_MAP = {
    "Timestamp [ms]": "timestamp_ms",
    "CPU cores": "cpu_cores",
    "CPU capacity provisioned [MHZ]": "cpu_provisioned",
    "CPU usage [MHZ]": "cpu_usage_mhz",
    "CPU usage [%]": "cpu_usage",
        "Memory capacity provisioned [KB]": "mem_provisioned",
    "Memory usage [KB]": "mem_usage",
    "Disk read throughput [KB/s]": "disk_read",
    "Disk write throughput [KB/s]": "disk_write",
    "Network received throughput [KB/s]": "net_rx",
    "Network transmitted throughput [KB/s]": "net_tx",
}
NEEDED = ["timestamp_ms", "cpu_usage", "mem_usage", "disk_read", "disk_write",
          "net_rx", "net_tx", "cpu_provisioned", "mem_provisioned"]


def parse_zip(zip_path: str) -> pd.DataFrame:
    zf = zipfile.ZipFile(zip_path)
    csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
    print(f"Found {len(csv_names)} per-VM files.")

    frames = []
    for name in csv_names:
        machine_id = re.sub(r"\.csv$", "", name.split("/")[-1], flags=re.IGNORECASE)
        with zf.open(name) as f:
            raw = f.read().decode("utf-8", errors="replace")
        vm_df = pd.read_csv(io.StringIO(raw), sep=r";\t|;\s*", engine="python", header=0)
        vm_df.columns = [c.strip() for c in vm_df.columns]
        vm_df = vm_df.rename(columns=RENAME_MAP)

        missing = [c for c in NEEDED if c not in vm_df.columns]
        if missing:
            print(f"  Skipping {name}: missing {missing}")
            continue

        vm_df["timestamp"] = pd.to_datetime(vm_df["timestamp_ms"], unit="ms", errors="coerce")
        vm_df["machine_id"] = machine_id
        frames.append(vm_df[["timestamp", "machine_id"] + NEEDED[1:]])

    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["timestamp"])
    print(f"Parsed {len(df)} rows across {df['machine_id'].nunique()} machines.")
    return df


def assign_chronological_split(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)
    df["split"] = "train"
    for mid, idx in df.groupby("machine_id").groups.items():
        idx = list(idx)
        n = len(idx)
        n_train = int(n * TRAIN_FRAC)
        n_val = int(n * VAL_FRAC)
        df.loc[idx[n_train:n_train + n_val], "split"] = "val"
        df.loc[idx[n_train + n_val:], "split"] = "test"
    return df


def scale_features(df: pd.DataFrame) -> pd.DataFrame:
    """Fit scalers on TRAIN rows only, transform all splits (no leakage)."""
    df = df.copy()
    train_mask = df["split"] == "train"

    feature_cols = ["cpu_usage", "mem_usage", "disk_read", "disk_write", "net_rx", "net_tx"]
    for col in feature_cols:
        if df.loc[train_mask, col].max() <= 0:
            continue
        scaler = MinMaxScaler(feature_range=(0, 100))
        scaler.fit(df.loc[train_mask, [col]])
        df[col] = scaler.transform(df[[col]]).flatten()

    for raw_col, scaled_col in [("cpu_provisioned", "cpu_provisioned_scaled"),
                                 ("mem_provisioned", "mem_provisioned_scaled")]:
        scaler = MinMaxScaler(feature_range=(0, 100))
        scaler.fit(df.loc[train_mask, [raw_col]])
        df[scaled_col] = scaler.transform(df[[raw_col]]).flatten()

    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["wastage_cpu"] = df["cpu_provisioned_scaled"] * (1 - df["cpu_usage"] / 100)
    df["wastage_mem"] = df["mem_provisioned_scaled"] * (1 - df["mem_usage"] / 100)
    df["sla_threshold"] = df.groupby("machine_id")["cpu_usage"].transform(
        lambda x: np.percentile(x, 95)
    )
    df["energy_estimate"] = (K1_ENERGY * df["cpu_provisioned_scaled"]
                              + K2_ENERGY * df["mem_provisioned_scaled"])
    return df


def audit(df: pd.DataFrame) -> bool:
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    clean = True
    for col in numeric_cols:
        if df[col].nunique() <= 1 and len(df) > 1:
            clean = False
            print(f"  [BROKEN] column={col!r} constant at {df[col].iloc[0]}")
    if clean:
        print("  Audit passed.")
    return clean


def main():
    df = parse_zip(ZIP_PATH)
    df = assign_chronological_split(df)
    df = scale_features(df)
    df = add_engineered_features(df)

    final_cols = ["timestamp", "machine_id", "split",
                  "cpu_usage", "mem_usage", "disk_read", "disk_write", "net_rx", "net_tx",
                  "cpu_provisioned_scaled", "mem_provisioned_scaled",
                  "wastage_cpu", "wastage_mem", "sla_threshold", "energy_estimate"]
    df = df[final_cols]

    print(f"\nFinal shape: {df.shape}")
    print(df["split"].value_counts())
    print("\n=== Audit ===")
    audit(df)

    df.to_csv(OUT_PATH, index=False)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()