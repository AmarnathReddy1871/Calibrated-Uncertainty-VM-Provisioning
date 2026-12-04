# Calibrated-Uncertainty VM Provisioning

### A Persistence-Anchored Recurrent Forecaster Coupled with Multi-Objective NSGA-II Scheduling

## Overview

Cloud infrastructure needs to allocate Virtual Machine (VM) resources efficiently while maintaining Service Level Agreement (SLA) requirements. Over-provisioning wastes resources and increases energy consumption, whereas under-provisioning can cause SLA violations and performance degradation.

This project proposes a **Calibrated-Uncertainty VM Provisioning Framework** that combines short-term resource utilization forecasting, uncertainty estimation, conformal calibration, and multi-objective optimization.

The system predicts future VM resource utilization and uses the uncertainty associated with those predictions to make more risk-aware provisioning decisions.

## Key Features

- **Resource Utilization Forecasting:** Predicts CPU, memory, and network-receive utilization five minutes ahead.
- **Persistence-Anchored Recurrent Model:** Uses historical telemetry to forecast future resource requirements while learning residual corrections over the latest observed values.
- **Uncertainty Estimation:** Uses Monte Carlo Dropout to estimate predictive uncertainty.
- **Conformal Calibration:** Recalibrates prediction intervals to restore marginal 95% coverage on the held-out calibration data.
- **Risk-Aware Provisioning:** Uses uncertainty-adjusted capacity estimates to reduce the risk of under-provisioning.
- **Multi-Objective Optimization:** Applies NSGA-II to balance resource wastage, SLA violations, and energy consumption.

## System Architecture

The proposed framework consists of four major stages:

1. **Data Processing:** Historical VM telemetry is extracted and prepared from the BitBrains fastStorage trace.
2. **Resource Forecasting:** A persistence-anchored recurrent forecasting model predicts CPU, memory, and network-receive utilization.
3. **Uncertainty Calibration:** Monte Carlo Dropout estimates uncertainty, and split-conformal calibration adjusts prediction interval widths.
4. **VM Scheduling:** A Risk-Weighted NSGA-II scheduler uses uncertainty-aware capacity estimates to optimize resource allocation.

## Dataset

The project uses the **BitBrains fastStorage trace (GWA-T-12)**.

| Dataset characteristic | Value |
|---|---:|
| Virtual Machines | 1,250 |
| Telemetry records | 11,221,800 |
| Sampling interval | 5 minutes |
| Forecast horizon | 5 minutes |
| Historical input window | 4 hours |
| Input channels | 6 |

The dataset provides historical VM telemetry used to train and evaluate the forecasting and provisioning framework.

**Note:** The original dataset archive (`fastStorage.zip`) is not included in this GitHub repository. It must be obtained separately before reproducing the experiments.

## Methodology

### 1. Persistence-Anchored Recurrent Forecasting

The forecasting model uses a four-hour historical telemetry window to predict resource utilization five minutes into the future.

Instead of directly predicting the next utilization value, the model learns a residual correction over the most recent observation:

**Prediction = Latest Observation + Predicted Residual**

This persistence-based initialization provides a stable starting point for learning temporal patterns.

The model is trained using Huber loss in inverse-hyperbolic-sine (asinh) space.

### 2. Uncertainty Estimation

Monte Carlo Dropout is used with **K = 30** stochastic forward passes to estimate predictive uncertainty.

The resulting prediction intervals are evaluated for their coverage and reliability.

### 3. Split-Conformal Calibration

Initial prediction intervals showed overconfidence, with coverage substantially below the nominal 95% target.

Split-conformal calibration is applied using a separate validation split to adjust the interval half-width.

This restores marginal 95% coverage, although it does not guarantee calibration for every individual VM.

### 4. Risk-Weighted NSGA-II Scheduling

The scheduler incorporates forecast uncertainty into the provisioning decision.

The provisioned capacity is calculated using:

**P = μ + b × h**

Where:

- `P` = Provisioned capacity
- `μ` = Predicted mean utilization
- `b` = Risk-weighting factor
- `h` = Calibrated prediction interval half-width

NSGA-II is used to optimize three objectives:

1. Resource wastage
2. SLA violation rate
3. Energy consumption

The scheduler is evaluated under matched SLA violation budgets of 2%, 5%, and 10%.

## Experimental Results

The proposed framework was evaluated using chronological machine-level data splits and held-out test windows.

Key experimental observations:

- Conformal calibration restored marginal 95% prediction interval coverage.
- The proposed approach achieved approximately **45–64% less wasted capacity** compared with the best reactive rolling-statistics policy, as reported in the project evaluation.
- NSGA-II further improved the resource allocation trade-offs.
- Attention and skip-connection variants did not demonstrate consistent improvements over the simpler forecasting approach.

## Technologies and Concepts

- Python
- Deep Learning
- Recurrent Neural Networks
- BiLSTM-style Forecasting
- Monte Carlo Dropout
- Conformal Prediction
- NSGA-II
- Multi-Objective Optimization
- Time-Series Forecasting
- Cloud Resource Management
- SLA-Aware VM Provisioning

## Repository Contents

This repository contains the implementation and research materials for the proposed forecasting and VM provisioning framework.

The large original dataset archive is intentionally excluded to keep the repository lightweight.

## Limitations

- Evaluation is based on a single BitBrains fastStorage trace.
- The experiments use trace-driven replay rather than a live cloud deployment.
- Marginal conformal coverage does not guarantee per-VM coverage.
- Results from the selected workload may not generalize to every cloud environment.

## Research Objective

The primary objective is to demonstrate how calibrated predictive uncertainty can improve VM provisioning decisions by balancing resource utilization, SLA reliability, and energy efficiency.

## Authors

- Amarnath Reddy
- Mohamed Youssouf Keita
- Kopparthi Rahul Anjaneya Reddy

**Institution:** SRM University-AP  
**Program:** B.Tech – Computer Science and Engineering  
**Project Year:** 2026

---

If you find this project useful, feel free to explore the repository and its implementation.
