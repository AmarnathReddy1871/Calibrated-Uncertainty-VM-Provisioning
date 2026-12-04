#!/usr/bin/env bash
# run_all.sh -- final experiment plan for the paper.
#
# BEFORE FIRST USE: in train_forecaster.py change
#       SEED = 42
# to
#       SEED = int(os.environ.get("SEED", 42))
#
# Usage:
#   bash run_all.sh                 # everything, EPOCHS=40 (recommended)
#   EPOCHS=20 bash run_all.sh       # same protocol as your current runs
#   STAGE=seeds bash run_all.sh     # only the 3-seed block
#   STAGE=horizons bash run_all.sh  # only the 30/60-minute horizons
#   STAGE=analysis bash run_all.sh  # only per-VM analysis + aggregation
#
# Every stage skips a model that already exists, so you can stop and resume.
# Use ONE EPOCHS value for everything: all baselines train with the same
# number of epochs as the main model (BASELINE_EPOCHS defaults to EPOCHS).

set -e
export PYTHONUNBUFFERED=1
EPOCHS=${EPOCHS:-40}
STAGE=${STAGE:-all}
SEEDS=${SEEDS:-"42 43 44"}

# Safety check: without the SEED patch every "seed" would be the same run.
if ! grep -q 'os.environ.get("SEED"' train_forecaster.py; then
  echo "ERROR: train_forecaster.py still has a hard-coded SEED."
  echo "Change  SEED = 42  to  SEED = int(os.environ.get(\"SEED\", 42))  and re-run."
  exit 1
fi

# ---------------------------------------------------------------------------
# Stage 1: three seeds, 5-minute horizon (the main results)
#   seed 42 : all baselines incl. ARIMA (ARIMA subset is chosen with the seed, so run it once)
#   others  : trees + neural baselines only
# ---------------------------------------------------------------------------
if [ "$STAGE" = "all" ] || [ "$STAGE" = "seeds" ]; then
  for S in $SEEDS; do
    (
      export SEED=$S RUN_TAG=s$S EPOCHS=$EPOCHS
      [ -f "forecaster_s$S.pt" ] || python train_forecaster.py
      python evaluate_and_compare.py
      if [ "$S" = "42" ]; then
        python all_baselines.py
      else
        ONLY=trees,vanilla_bilstm,attn_no_skip,bigru,mlp python all_baselines.py
      fi
      python scheduler.py
    )
  done
fi

# ---------------------------------------------------------------------------
# Stage 2: longer horizons (30 and 60 minutes), seed 42 only.
#   ARIMA is skipped automatically for horizon > 1.
# ---------------------------------------------------------------------------
if [ "$STAGE" = "all" ] || [ "$STAGE" = "horizons" ]; then
  for H in 6 12; do
    (
      export SEED=42 RUN_TAG=s42 EPOCHS=$EPOCHS HORIZON=$H
      [ -f "forecaster_s42_h$H.pt" ] || python train_forecaster.py
      python evaluate_and_compare.py
      ONLY=trees,vanilla_bilstm,bigru python all_baselines.py
    )
  done
fi

# ---------------------------------------------------------------------------
# Stage 3: per-VM accuracy/calibration, spike analysis, aggregation
# ---------------------------------------------------------------------------
if [ "$STAGE" = "all" ] || [ "$STAGE" = "analysis" ]; then
  for S in $SEEDS; do
    ( export SEED=$S RUN_TAG=s$S; python per_vm_analysis.py )
  done
  python aggregate_seeds.py
fi

echo "Finished. Send back: seed_summary/, results_s42/ (all CSVs + PNGs), results_s43/, results_s44/."