# E1 Baseline Update — Short Summary

## Overview
A recent E1 run on the Heart dataset improved metrics across all three methods—most notably **FedAvg**, which caught up to **centralized** on F1 (`0.698` worst-site, `0.834` mean) and narrowed the AUC gap.

## Key Changes Driving the Gain
* **Heart preprocessing (`data/data_preparation/prepare_heart.py`):** Replaced prior scaling/imputation with zero-as-missing handling (`chol == 0`, `trestbps == 0` → reference-pool median) and `reference_pool`-only mean/std scaling, removing heavy low-value distortion (especially in `switzerland` and `va`).
* **Training batch size (`baselines/run_baseline.py`):** Changed `BATCH` from `16` to `8` (`ROUNDS=50, EPOCHS=1, LR=0.01`).
* **Unrelated to E1:** `data/data_preparation/prepare_cdc.py` was also updated, but E1 only loads Heart data.

## Metrics Snapshot (5-Seed Mean)
| Method | Worst-Site F1 (Prev → New) | Mean F1 (Prev → New) | Worst-Site AUC (Prev → New) | Pooled AUC (Prev → New) |
| :--- | :---: | :---: | :---: | :---: |
| `centralized` | ~0.678 → 0.698 | ~0.828 → 0.834 | ~0.642 → 0.661 | ~0.871 → 0.866 |
| `fedavg` | ~0.667 → 0.698 | ~0.815 → 0.834 | ~0.602 → 0.649 | ~0.849 → 0.858 |
| `local_only` | ~0.698 → 0.725 | ~0.833 → 0.848 | ~0.658 → 0.714 | ~0.871 → 0.875 |

## Action Items / Gotchas
* **Fix output path in `baselines/run_baseline.py`:** `parents[2]` resolved `PROJECT_ROOT` to `C:\Users\LENOVO`, saving outputs to `C:\Users\LENOVO\data\results` instead of `FINAL YEAR\data\results`.
* **Verify CSVs:** Local `.\data\results\e1_*.csv` files were still from `3:02:44 PM` while `heart_ready.csv` updated at `10:32:01 PM` (2026-12-21).
* **Repo hygiene:** Normalize CRLF (`^M`) line endings and keep untracked/generated artifacts out of unintended diffs.