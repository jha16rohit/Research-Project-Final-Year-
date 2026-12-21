# Experiment Overview & E1 Results

## Datasets & Setup
We collected two datasets:
1. **Heart Disease Dataset**: Came from four hospitals (`cleveland`, `hungary`, `switzerland`, `va`). FLamby was used only as the toolkit that pointed us to it. We cleaned the heart data into the 10 features and the 740 patients FLamby uses.
2. **CDC Diabetes Health Indicators**: We created 10 simulated ("pretend") hospitals of 1,000 patients each from a 10,000-patient subset.

## Patient Roles
Each patient was assigned one of four roles:
* **Training (`protected`)**: Each hospital trains its own local model on these patients.
* **Reference (`reference_pool`)**: A small set the server keeps to judge whether a hospital's update looks trustworthy.
* **Calibration (`calibration`)**: Used later to tune the fix.
* **Test (`test`)**: Locked away and used only for the final scores.

---

## E1 Results (Mean over 5 seeds $\pm$ standard deviation)

| Method | `worst_site_f1` (mean $\pm$ std) | `mean_f1` (mean $\pm$ std) | `worst_site_auc` (mean $\pm$ std) | `pooled_auc` (mean $\pm$ std) |
| :--- | :---: | :---: | :---: | :---: |
| **centralized** | 0.678 $\pm$ 0.012 | 0.828 $\pm$ 0.005 | 0.642 $\pm$ 0.031 | 0.871 $\pm$ 0.002 |
| **fedavg** | 0.667 $\pm$ 0.022 | 0.815 $\pm$ 0.012 | 0.602 $\pm$ 0.056 | 0.849 $\pm$ 0.011 |
| **local_only** | 0.698 $\pm$ 0.022 | 0.833 $\pm$ 0.007 | 0.658 $\pm$ 0.056 | 0.871 $\pm$ 0.006 |

### Per-Site F1 (Mean over seeds)

| Method | `cleveland` | `hungary` | `switzerland` | `va` |
| :--- | :---: | :---: | :---: | :---: |
| **centralized** | 0.816 | 0.678 | 0.968 | 0.849 |
| **fedavg** | 0.816 | 0.667 | 0.930 | 0.847 |
| **local_only** | 0.794 | 0.698 | 0.968 | 0.871 |