# CDC Diabetes Dataset Splits

## Summary
* **Patients per role**: `protected`: 7000, `test`: 2000, `calibration`: 500, `reference_pool`: 500
* **Reference sets**: `R1_balanced`: 100, `R2_proportional`: 100, `R3_skewed`: 95
* **Missing values**: `False`

---

## $\kappa = 100$ (`cdc_kappa100_ready.csv`)

| Client | Patients | Diabetic Rate |
| :---: | :---: | :---: |
| 0 | 1000 | 0.143 |
| 1 | 1000 | 0.172 |
| 2 | 1000 | 0.127 |
| 3 | 1000 | 0.140 |
| 4 | 1000 | 0.132 |
| 5 | 1000 | 0.131 |
| 6 | 1000 | 0.178 |
| 7 | 1000 | 0.118 |
| 8 | 1000 | 0.118 |
| 9 | 1000 | 0.122 |

---

## $\kappa = 10$ (`cdc_kappa10_ready.csv`)

| Client | Patients | Diabetic Rate |
| :---: | :---: | :---: |
| 0 | 1000 | 0.136 |
| 1 | 1000 | 0.277 |
| 2 | 1000 | 0.098 |
| 3 | 1000 | 0.140 |
| 4 | 1000 | 0.111 |
| 5 | 1000 | 0.106 |
| 6 | 1000 | 0.312 |
| 7 | 1000 | 0.056 |
| 8 | 1000 | 0.073 |
| 9 | 1000 | 0.072 |