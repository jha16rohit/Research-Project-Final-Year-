# Heart Disease & Raw Data Audit

## Model Inputs & Scaling Check
* **Model inputs (15)**: `['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'sex', 'fbs', 'exang', 'cp_1', 'cp_2', 'cp_3', 'cp_4', 'restecg_0', 'restecg_1', 'restecg_2']`
* **Mean of scaled numeric columns on training data (expected $\approx 0$)**:
  * `age`: `0.0`
  * `trestbps`: `-0.0`
  * `chol`: `-0.0`
  * `thalach`: `-0.0`
  * `oldpeak`: `-0.0`

---

## Heart Disease Split Manifest (740 Patients)

### Rows per Site and Split

| Site | `calibration` | `protected` | `reference_pool` | `test` | **All** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `cleveland` | 20 | 139 | 40 | 104 | **303** |
| `hungary` | 18 | 120 | 34 | 89 | **261** |
| `switzerland` | 3 | 21 | 6 | 16 | **46** |
| `va` | 8 | 60 | 17 | 45 | **130** |
| **All** | **49** | **340** | **97** | **254** | **740** |

### Positives per Site and Split

| Site | `calibration` | `protected` | `reference_pool` | `test` | **All** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `cleveland` | 9 | 64 | 18 | 48 | **139** |
| `hungary` | 7 | 45 | 13 | 33 | **98** |
| `switzerland` | 3 | 21 | 6 | 15 | **45** |
| `va` | 6 | 47 | 13 | 35 | **101** |
| **All** | **25** | **177** | **50** | **131** | **383** |

### Reference Conditions (Records Drawn)
* `R1_balanced`: 24
* `R2_proportional`: 24
* `R3_skewed`: 24
* **Status**: All size checks passed.

### Feature Filtering Rule Comparison

| Site | Rule A (10 features) | Rule B (9 features, no `chol`) |
| :--- | :--- | :--- |
| `cleveland` | 303 (`pos=139`) | 303 (`pos=139`) |
| `hungary` | 261 (`pos=98`) | 284 (`pos=103`) |
| `switzerland` | 46 (`pos=45`) | 46 (`pos=45`) |
| `va` | 130 (`pos=101`) | 134 (`pos=105`) |

---

## Raw Files Inventory
Directory: `C:\Users\LENOVO\Desktop\FINAL YEAR\raw`

```text
cdc\cdc_diabetes_10k.csv                                     455.6 KB
cdc\cdc_diabetes_full.csv                                  11552.7 KB
heart\license_agreement_fed_heart_disease                      0.0 KB
heart\processed.cleveland.data                                18.0 KB
heart\processed.hungarian.data                                10.0 KB
heart\processed.switzerland.data                               4.0 KB
heart\processed.va.data                                        6.6 KB
heart_disease\ask-detrano                                      0.6 KB
heart_disease\bak                                              6.6 KB
heart_disease\cleve.mod                                       23.4 KB
heart_disease\cleveland.data                                  59.2 KB
heart_disease\costs\heart-disease.cost                         0.2 KB
heart_disease\costs\heart-disease.delay                        0.2 KB
heart_disease\costs\heart-disease.expense                      0.3 KB
heart_disease\costs\heart-disease.group                        0.1 KB
heart_disease\costs\heart-disease.README                       2.5 KB
heart_disease\costs\Index                                      0.2 KB
heart_disease\heart-disease.names                              9.8 KB
heart_disease\heart_all_sites.csv                             59.6 KB
heart_disease\hungarian.data                                  60.7 KB
heart_disease\Index                                            0.6 KB
heart_disease\long-beach-va.data                              39.0 KB
heart_disease\new.data                                       380.6 KB
heart_disease\processed.cleveland.data                        18.0 KB
heart_disease\processed.hungarian.data                        10.0 KB
heart_disease\processed.switzerland.data                       4.0 KB
heart_disease\processed.va.data                                6.6 KB
heart_disease\reprocessed.hungarian.data                      10.8 KB
heart_disease\switzerland.data                                24.1 KB
heart_disease\WARNING                                          0.4 KB
```

---

## Raw Data Validation Checks

### Heart Disease (4 Hospitals)
* **`[cleveland]`**: raw=303, complete rows=297, positives (`target>0`)=139
  * Missing per column: `{'ca': 4, 'thal': 2}`
  * `chol == 0` rows: 0 | `trestbps == 0` rows: 0
  * `PASS` cleveland: raw rows 303 (expected 303)
  * `PASS` cleveland: 14 attribute columns present
* **`[hungary]`**: raw=294, complete rows=1, positives (`target>0`)=106
  * Missing per column: `{'trestbps': 1, 'chol': 23, 'fbs': 8, 'restecg': 1, 'thalach': 1, 'exang': 1, 'slope': 190, 'ca': 291, 'thal': 266}`
  * `chol == 0` rows: 0 | `trestbps == 0` rows: 0
  * `PASS` hungary: raw rows 294 (expected 294)
  * `PASS` hungary: 14 attribute columns present
* **`[switzerland]`**: raw=123, complete rows=0, positives (`target>0`)=115
  * Missing per column: `{'trestbps': 2, 'fbs': 75, 'restecg': 1, 'thalach': 1, 'exang': 1, 'oldpeak': 6, 'slope': 17, 'ca': 118, 'thal': 52}`
  * `chol == 0` rows: 123 | `trestbps == 0` rows: 0
  * `PASS` switzerland: raw rows 123 (expected 123)
  * `PASS` switzerland: 14 attribute columns present
* **`[va]`**: raw=200, complete rows=1, positives (`target>0`)=149
  * Missing per column: `{'trestbps': 56, 'chol': 7, 'fbs': 7, 'thalach': 53, 'exang': 53, 'oldpeak': 56, 'slope': 102, 'ca': 198, 'thal': 166}`
  * `chol == 0` rows: 49 | `trestbps == 0` rows: 1
  * `PASS` va: raw rows 200 (expected 200)
  * `PASS` va: 14 attribute columns present
* **`PASS`** heart total raw rows 920 (expected 920)
* **Complete rows per site (candidate counts for the split manifest)**:
  * `cleveland`: 297
  * `hungary`: 1
  * `va`: 1
* **Combined csv in `raw/heart_disease`**: `['heart_all_sites.csv']`

### CDC Diabetes Health Indicators
* **`PASS`** full shape `(253680, 22)` (expected `(253680, 22)`)
* **`PASS`** all 22 expected columns present
* **`PASS`** no missing values
* **Positives**: `35346`, rate: `0.139` (expected about `0.139`)
* **`PASS`** 10k subset has `10000` rows
* **`PASS`** 10k subset columns match full file
* **10k subset positive rate**: `0.138`

### Summary
All checks passed.