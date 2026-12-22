# How to Run Everything in This Project

Checked against the current repo (`rohit` branch, commit `a07d79a`) on **22 Dec 2026**.
Only this guide was updated. No Python, data, or result files were changed.

- **Project root:** `D:\Assets\final year\Project code\Research-Project-Final-Year-`
- **Shell used below:** Windows PowerShell. All commands are copy-paste ready.
- If you use **Command Prompt (cmd)**, replace `cd "..."` with `cd /d "..."`.

---

## 0. Read this first: current status and known issues

### 0.1 Path check result

All working scripts now resolve paths correctly relative to their own file, so **no folder links/junctions are needed anymore** (the old junction steps in the previous version of this guide are obsolete).

| File | Path resolution | Status right now |
|---|---|---|
| `data\data_collection\check_data.py` | `parent.parent` -> `data` folder | **Works** (verified: `All checks passed.`) |
| `data\data_collection\check_features.py` | `parent.parent` -> `data` folder | **Works** (old hard-coded `C:\Users\LENOVO` path is gone) |
| `data\data_collection\make_split.py` | `parent.parent` -> `data` folder | **Works** (verified in a temp copy: same manifest) |
| `data\data_collection\uci_diabetes.py` | `parent.parent` -> `data` folder | Optional download; needs `ucimlrepo` + internet; overwrites raw CDC files |
| `data\data_collection\uci_heart.py` | `parent.parent` -> `data` folder | Optional download; needs internet; re-extracts raw heart files |
| `data\data_preparation\prepare_cdc.py` | `parents[1]` -> `data` folder | **Works** (verified in a temp copy) |
| `data\data_preparation\prepare_heart.py` | `parents[1]` -> `data` folder | **BROKEN by merge** (`NameError: name 'm' is not defined`); needs code fix, see 3.4 |
| `baselines\fl_common.py` | `parent.parent` -> project root | Helper library, **do not run directly** |
| `baselines\run_baseline.py` | uses `ROOT` from `fl_common` | **BROKEN by merge** (unresolved conflict markers -> `SyntaxError`); needs code fix, see 3.5 |
| `baselines\dp_pilot.py` | adds project root to `sys.path` | Code is valid, but `opacus` is **not installed**; see 3.7 |

### 0.2 Data issues found in the current repo

1. **Corrupted CDC ready CSVs:** `data\processed\cdc_kappa100_ready.csv` and `data\processed\cdc_kappa10_ready.csv` currently start with `<<<<<<< HEAD` and contain 20,005 lines with git conflict markers (unresolved merge from commit `a07d79a`).
   - Fix: just run the working `prepare_cdc.py` (section 1). It overwrites both files cleanly (10,001 lines each: header + 10,000 patients).
2. **Broken Python files from the same merge:** `baselines\run_baseline.py` and `data\data_preparation\prepare_heart.py`. Details and exact fixes are in sections 3.4 and 3.5.
3. **Valid generated files already present:**
   - `data\processed\heart_ready.csv` (740 rows, 22 columns) and `data\processed\scaler_stats.json` (15 features) are valid, so `run_baseline.py` and `dp_pilot.py` can use them even though `prepare_heart.py` cannot currently regenerate them.
   - `data\results_v2\e1_summary.csv` / `e1_per_site.csv` and `data\results\dp_pilot_summary.csv` / `dp_pilot_per_site.csv` are valid existing outputs.
   - `data\processed\heart_manifest.csv` (740 rows) is valid.
4. **Environment on this PC:**
   - `.venv` already exists, is **Python 3.10.22**, and has `numpy 2.2.6`, `pandas 2.3.3`, `scikit-learn 1.7.2`, `scipy 1.15.3`, `torch 2.14.1+cpu`.
   - `opacus` (needed only for `dp_pilot.py`) and `ucimlrepo` (needed only for `uci_diabetes.py`) are **not installed**.
   - `requirements.txt` pins the core packages but does **not** include `opacus` or `ucimlrepo`.

> The "fix" snippets in this guide are shown for reference only. They were not applied because only this Markdown file was to be edited.

---

## 1. Quick answer: run `prepare_cdc.py` (also repairs the corrupted CDC CSVs)

`prepare_cdc.py` is in:

```text
D:\Assets\final year\Project code\Research-Project-Final-Year-\data\data_preparation
```

It reads the CDC 10,000-row sample using `ROOT = Path(__file__).resolve().parents[1]` (which resolves to the `data` folder), so **it works from any current folder and needs no junction links**.

- **Input:** `data\raw\cdc\cdc_diabetes_10k.csv`
- **Outputs:**
  - `data\processed\cdc_kappa100_ready.csv` (hospitals similar / near-IID)
  - `data\processed\cdc_kappa10_ready.csv` (hospitals different / non-IID)
  - `data\processed\cdc_kappa100_meta.json`
  - `data\processed\cdc_kappa10_meta.json`

Run from the project root:

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-"
.\.venv\Scripts\python.exe .\data\data_preparation\prepare_cdc.py
```

Expected console output starts with:

```text
===== kappa = 100  ->  cdc_kappa100_ready.csv =====
```

and ends with:

```text
Any missing values? False
```

Check that the outputs are clean (no conflict markers) and have the right size:

```powershell
Get-ChildItem ".\data\processed\cdc_kappa*"
Select-String -Path ".\data\processed\cdc_kappa*.csv" -Pattern "^<<<<<<<"
```

- `Select-String` should print nothing (no matches).
- Each ready CSV should be 10,001 lines (1 header + 10,000 rows).
- In version 3 of the script, CDC ready files contain `R1_balanced` and `R3_skewed` only (no `R2_proportional`; that column exists only in the heart files).

Note: `cdc_alpha0p3_ready.csv` and `cdc_alpha1p0_ready.csv` in `data\processed` are older files and are **not** touched by this script.

---

## 2. One-time Python setup

### 2.1 Go to the project root and check Python

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-"
.\.venv\Scripts\python.exe --version
```

On this PC the existing `.venv` reports:

```text
Python 3.10.22
```

If `.venv` is missing, create it (prefer the Python 3.10 path in section 2.4 if the default Python is 3.14):

```powershell
python -m venv .venv
```

### 2.2 Install the packages

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install numpy pandas scikit-learn
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install opacus
.\.venv\Scripts\python.exe -m pip install ucimlrepo
```

What each package is for:

| Package | Needed for |
|---|---|
| `numpy` | `prepare_cdc.py`, `prepare_heart.py`, `make_split.py`, baselines |
| `pandas` | all data scripts and baselines |
| `scikit-learn` | `prepare_cdc.py`, `prepare_heart.py`, `make_split.py`, `run_baseline.py`, `dp_pilot.py` |
| `torch` | `baselines\run_baseline.py`, `baselines\dp_pilot.py` |
| `opacus` | **only** `baselines\dp_pilot.py` (DP-SGD) |
| `ucimlrepo` | **only** `data\data_collection\uci_diabetes.py` (optional re-download; raw data already present) |

Alternative using the pinned file:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install opacus
.\.venv\Scripts\python.exe -m pip install ucimlrepo
```

(`requirements.txt` pins `torch==2.14.1+cpu`, which is why the PyTorch CPU index URL is needed; it does not list `opacus` or `ucimlrepo`.)

For `prepare_cdc.py` alone, `numpy pandas scikit-learn` are enough. If the full `torch` download is too large/slow, the CPU-only command above is enough.

### 2.3 Check that the packages work

```powershell
.\.venv\Scripts\python.exe -c "import numpy, pandas, sklearn; print('CDC packages OK')"
.\.venv\Scripts\python.exe -c "import torch; print('torch', torch.__version__)"
.\.venv\Scripts\python.exe -c "import opacus; print('opacus', opacus.__version__)"
```

If the `opacus` line fails with `ModuleNotFoundError`, install it with the command in 2.2. It is only required before running `dp_pilot.py`.

### 2.4 If setup fails on this PC

Checked on this PC (22 Dec 2026):

- `.venv\pyvenv.cfg` points to `C:\Users\ASUS\AppData\Roaming\uv\python\cpython-3.10.22-windows-x86_64-none` and has version `3.10.22`; that path exists.
- A Python 3.14 is also installed (`py -0p` shows `-V:3.14[-64]`). Earlier, on Python 3.14, importing `scikit-learn` failed with:

  ```text
  ImportError: DLL load failed while importing _openmp_helpers: An Application Control policy has blocked this file.
  ```

If you get that DLL error, recreate `.venv` using the Python 3.10.22 on this PC:

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-"
Remove-Item -Recurse -Force .venv
& "C:\Users\ASUS\AppData\Roaming\uv\python\cpython-3.10.22-windows-x86_64-none\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pandas scikit-learn
```

Then add `torch`, `opacus`, and `ucimlrepo` only if you need them:

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install opacus
.\.venv\Scripts\python.exe -m pip install ucimlrepo
```

### 2.5 Activating the environment (optional)

You do **not** need to activate `.venv` if you call `.\.venv\Scripts\python.exe` directly as shown above. If you prefer activation:

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-"
.\.venv\Scripts\Activate.ps1
python .\data\data_preparation\prepare_cdc.py
```

If PowerShell blocks activation, run this once in the same window:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

In a fresh terminal on this PC, `python` may resolve to the system Python 3.14 instead of `.venv`; always using `.\.venv\Scripts\python.exe` avoids that.

---

## 3. How to run every file

All commands below use the `.venv` Python directly, so activation is not required. The data scripts resolve paths from their own file location (`Path(__file__)`), so the commands work from the project root. `run_baseline.py` and `dp_pilot.py` import the `baselines` package, so run those from the **project root** with `-m`.

### 3.1 `data\data_collection\check_data.py`

- **What it does:** checks the raw heart and CDC files and prints `PASS` / `FAIL`.
- **Needs:** `pandas`.
- **Reads:** `data\raw\heart\processed.*.data`, `data\raw\cdc\cdc_diabetes_full.csv`, `data\raw\cdc\cdc_diabetes_10k.csv` (does not write anything; no links needed).
- **Expected last line:** `All checks passed.`
- **Verified:** passes now on this repo.

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-"
.\.venv\Scripts\python.exe .\data\data_collection\check_data.py
```

---

### 3.2 `data\data_collection\make_split.py`

- **What it does:** creates the heart patient roles (protected / reference / calibration / test) and the three reference sets.
- **Needs:** `numpy`, `pandas`, `scikit-learn`.
- **Reads:** `data\raw\heart\processed.cleveland.data`, `processed.hungarian.data`, `processed.switzerland.data`, `processed.va.data`
- **Writes:** `data\processed\heart_manifest.csv` (740 rows)
- **Note:** overwrites the existing manifest. The split is deterministic (`SEED = 2026`), so the result is identical (verified in a temp copy: byte-for-byte same manifest).

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-"
.\.venv\Scripts\python.exe .\data\data_collection\make_split.py
```

Expected last line:

```text
All checks passed. Saved: ...\data\processed\heart_manifest.csv
```

---

### 3.3 `data\data_preparation\prepare_cdc.py`

See section 1 for full details. Short version:

- **Needs:** `numpy`, `pandas`, `scikit-learn`.
- **Reads:** `data\raw\cdc\cdc_diabetes_10k.csv`
- **Writes:** `data\processed\cdc_kappa100_ready.csv`, `cdc_kappa10_ready.csv`, `cdc_kappa100_meta.json`, `cdc_kappa10_meta.json`

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-"
.\.venv\Scripts\python.exe .\data\data_preparation\prepare_cdc.py
```

---

### 3.4 `data\data_preparation\prepare_heart.py` — BROKEN, needs a small code fix

- **What it is supposed to do:** scale numeric heart features, fill impossible zeros (`chol`, `trestbps`) with reference-pool medians, turn categories (`cp`, `restecg`) into 0/1 columns.
- **Reads (intended):** `data\processed\heart_manifest.csv`
- **Writes (intended):** `data\processed\heart_ready.csv`, `data\processed\scaler_stats.json`, `data\processed\data_dictionary.csv`
- **Needs:** `pandas`, `numpy`, `scikit-learn`.

**Current error (verified):**

```powershell
.\.venv\Scripts\python.exe .\data\data_preparation\prepare_heart.py
```

```text
Traceback (most recent call last):
  File "...\data\data_preparation\prepare_heart.py", line 35, in <module>
    raw = m.copy()
NameError: name 'm' is not defined
```

**Why:** merge commit `a07d79a` left `prepare_heart.py` incomplete:

- `m` is never loaded from `heart_manifest.csv`.
- `json` is never imported (used at line 77 for `json.dump`).
- `FEATURES` is never defined (used in `scaler_stats.json` and prints).
- A leftover CDC function `partition_equal_size` (lines 63–72) references undefined `N_CLIENTS`; it is never called, so it does not crash, but it should be deleted. `SCALE_COLS` is also a harmless leftover.

**Minimal fix needed in `data\data_preparation\prepare_heart.py` (not applied by this guide):**

1. Add the `json` import next to the other imports:

   ```python
   import json
   ```

2. Insert these two lines after the `BINARY = [...]` line and before `# ---------- STEP 1 ...`:

   ```python
   FEATURES = NUMERIC + BINARY + [f"{col}_{lv}" for col, levels in CATEGORY.items() for lv in levels]
   m = pd.read_csv(OUT / "heart_manifest.csv")
   ```

   (This produces the same 15 features already stored in `data\processed\scaler_stats.json`: `age, trestbps, chol, thalach, oldpeak, sex, fbs, exang, cp_1..cp_4, restecg_0..restecg_2`.)

3. Optionally delete the unused `partition_equal_size` function (lines 63–72) and the unused `SCALE_COLS` line.

Verified in a temp copy: with those additions the script runs, ends with `Any missing values left? False` and `Saved: ...\heart_ready.csv`, and reproduces the exact same shape (740, 22), columns, and feature list as the checked-in `heart_ready.csv` / `scaler_stats.json`.

**Important:** you do **not** need to run it right now for the baselines/DP scripts, because valid `heart_ready.csv` and `scaler_stats.json` already exist in `data\processed`. Only rerun it after fixing the file (for example after regenerating `heart_manifest.csv`).

Run after fixing:

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-"
.\.venv\Scripts\python.exe .\data\data_preparation\prepare_heart.py
```

---

### 3.5 `baselines\run_baseline.py` — BROKEN, needs merge-conflict fix

- **What it does:** runs experiment E1 (centralized, local_only, fedavg for 5 seeds: 11, 22, 33, 44, 55).
- **Needs:** `torch`, `numpy`, `pandas`, `scikit-learn`; `data\processed\heart_ready.csv` and `data\processed\scaler_stats.json` (both already valid in repo).
- **Writes (intended):** `data\results_v2\e1_summary.csv`, `data\results_v2\e1_per_site.csv`
- **Reads:** `data\processed\heart_ready.csv`, `data\processed\scaler_stats.json` (through `baselines\fl_common.py`).
- **Runtime:** about 1 minute for all 5 seeds.

**Current error (verified):**

```powershell
.\.venv\Scripts\python.exe -m baselines.run_baseline
```

```text
  File "...\baselines\run_baseline.py", line 30
    >>>>>>> 8c321cd7b2dd50f4135b240b32a17f8f4e29bfce
            ^
SyntaxError: invalid decimal literal
```

**Why:** lines 23–30 of `baselines\run_baseline.py` still contain unresolved git merge conflict markers:

```text
<<<<<<< HEAD
OUT = PROJECT_ROOT / "data" / "results_v2"   # new results; old "results" stays untouched
=======
SEEDS = [11, 22, 33, 44, 55]
ROUNDS, EPOCHS, LR, BATCH = 50, 1, 0.01, 8

OUT = ROOT / "data" / "results_v2"
>>>>>>> 8c321cd7b2dd50f4135b240b32a17f8f4e29bfce
```

Also `PROJECT_ROOT` is not defined in the current file (the old `BASE_DIR` / `PROJECT_ROOT` setup lines from an earlier commit are gone), while `ROOT` is already imported from `baselines.fl_common` and equals the project root. Lines 20–21 already define `SEEDS` and `ROUNDS, EPOCHS, LR, BATCH`.

**Minimal fix needed (not applied by this guide):**

Delete lines 23–30 (the whole `<<<<<<<` ... `>>>>>>>` block) and replace them with:

```python
OUT = ROOT / "data" / "results_v2"
```

Verified in a temp copy: after this one-line replacement, running `.\.venv\Scripts\python.exe -m baselines.run_baseline` from the project root completes and writes `e1_summary.csv` and `e1_per_site.csv` to `data\results_v2`.

Run after fixing, from the **project root**:

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-"
.\.venv\Scripts\python.exe -m baselines.run_baseline
```

Notes:

- Use the project-root command with `-m`. Running `python run_baseline.py` from inside the `baselines` folder fails with `ModuleNotFoundError: No module named 'baselines'` unless you also restore the old `sys.path` block.
- Output goes to `data\results_v2\` (not `data\results\`). The old `data\results\e1_summary.csv` and `e1_per_site.csv` are from an older run and are left untouched.
- Valid `data\results_v2\e1_summary.csv` and `e1_per_site.csv` already exist in the repo from a previous run, so you only need to rerun this after fixing the file if you want fresh results.

---

### 3.6 `baselines\fl_common.py`

Do **not** run this directly. It is a helper library imported by `run_baseline.py` and `dp_pilot.py`. Running it does nothing useful. It resolves `ROOT` to the project root and loads `data\processed\heart_ready.csv` + `data\processed\scaler_stats.json`.

---

### 3.7 `baselines\dp_pilot.py` — NEW (DP pilot, T11/T12)

- **What it does:** adds DP-SGD (Opacus) to FedAvg logistic regression, 3 conditions × 5 seeds:
  - `clip_only` = clipping only, no noise
  - `eps8` = clipping + DP noise for target epsilon = 8
  - `eps4` = clipping + DP noise for target epsilon = 4
  (delta = 1e-5, clip = 1.0, 50 rounds, 1 local epoch, lr 0.01, batch 8.)
- **Needs:** `torch`, `numpy`, `pandas`, `scikit-learn`, **`opacus`**; existing `data\processed\heart_ready.csv` and `scaler_stats.json`.
- **Reads:** `data\processed\heart_ready.csv`, `data\processed\scaler_stats.json` (through `baselines\fl_common.py`).
- **Writes:** `data\results\dp_pilot_summary.csv`, `data\results\dp_pilot_per_site.csv` (overwrites the existing copies).
- **Runtime:** about 100 seconds total (~6–7 s per run × 15 runs, based on the existing `runtime_s` column in `dp_pilot_summary.csv`).

**Current blocker (verified):**

```powershell
.\.venv\Scripts\python.exe -m baselines.dp_pilot
```

```text
  File "...\baselines\dp_pilot.py", line 31, in <module>
    from opacus import PrivacyEngine
ModuleNotFoundError: No module named 'opacus'
```

Install `opacus` once, then run from the **project root**:

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-"
.\.venv\Scripts\python.exe -m pip install opacus
.\.venv\Scripts\python.exe -m baselines.dp_pilot
```

Notes:

- The script inserts the project root into `sys.path` itself and has an `if __name__ == "__main__":` guard, so `.\.venv\Scripts\python.exe .\baselines\dp_pilot.py` also works from the root; the `-m` command is the canonical one.
- Valid `data\results\dp_pilot_summary.csv` and `dp_pilot_per_site.csv` already exist in the repo from a previous run.

---

### 3.8 Other `data\data_collection` scripts (paths are fixed; all optional)

The old hard-coded paths (`C:\Users\LENOVO\...` and `D:\Assets\final year\dataset\...`) no longer exist in these files. All three now use `Path(__file__).resolve().parent.parent`, which resolves to the `data` folder.

| File | What it does now | Needs | Writes |
|---|---|---|---|
| `check_features.py` | Prints rule A vs rule B patient counts per heart site (diagnostic only) | `pandas` | nothing |
| `uci_diabetes.py` | Re-downloads UCI CDC diabetes dataset (id 891), makes the 10k sample | `ucimlrepo`, internet | overwrites `data\raw\cdc\cdc_diabetes_full.csv` and `cdc_diabetes_10k.csv` |
| `uci_heart.py` | Re-downloads UCI heart+disease.zip, extracts into `data\raw\heart`, builds combined CSV | `pandas`, internet | extracts into `data\raw\heart`; writes `data\raw\heart\heart_all_sites.csv` |

`check_features.py` works now (verified):

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-"
.\.venv\Scripts\python.exe .\data\data_collection\check_features.py
```

`uci_diabetes.py` and `uci_heart.py` are **not needed** in the normal pipeline because the raw data is already present. Avoid rerunning them unless you intentionally want to re-download/overwrite the raw files:

```powershell
# optional only
.\.venv\Scripts\python.exe .\data\data_collection\uci_diabetes.py
.\.venv\Scripts\python.exe .\data\data_collection\uci_heart.py
```

---

## 4. Full pipeline order (copy-paste)

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-"

# 0) Optional environment check / installs
.\.venv\Scripts\python.exe --version
# Needed only for dp_pilot:
.\.venv\Scripts\python.exe -m pip install opacus

# 1) Optional raw data check (works now)
.\.venv\Scripts\python.exe .\data\data_collection\check_data.py

# 2) Heart split manifest (works now; deterministic, writes data\processed\heart_manifest.csv)
.\.venv\Scripts\python.exe .\data\data_collection\make_split.py

# 3) Heart ready data
#    BLOCKED: prepare_heart.py is broken by a bad merge (see section 3.4).
#    Valid heart_ready.csv and scaler_stats.json already exist in data\processed, so skip this
#    unless you apply the 3.4 fix first:
# .\.venv\Scripts\python.exe .\data\data_preparation\prepare_heart.py

# 4) CDC ready data (works now; also repairs the conflict-marker CDC CSVs in data\processed)
.\.venv\Scripts\python.exe .\data\data_preparation\prepare_cdc.py

# 5) E1 baselines
#    BLOCKED: run_baseline.py has conflict markers (see section 3.5).
#    Valid results already exist in data\results_v2. After applying the 3.5 fix, uncomment:
# .\.venv\Scripts\python.exe -m baselines.run_baseline

# 6) DP pilot (needs opacus; writes data\results\dp_pilot_summary.csv and dp_pilot_per_site.csv)
.\.venv\Scripts\python.exe -m baselines.dp_pilot
```

---

## 5. Output files and which script creates them

| Output file | Created by | Current state in repo |
|---|---|---|
| `data\processed\heart_manifest.csv` | `make_split.py` | valid (740 rows) |
| `data\processed\heart_ready.csv` | `prepare_heart.py` | valid (740 rows, 22 cols); script currently broken |
| `data\processed\scaler_stats.json` | `prepare_heart.py` | valid; script currently broken |
| `data\processed\data_dictionary.csv` | `prepare_heart.py` | valid (older copy) |
| `data\processed\cdc_kappa100_ready.csv` | `prepare_cdc.py` | **corrupted by conflict markers; rerun `prepare_cdc.py` to fix** |
| `data\processed\cdc_kappa100_meta.json` | `prepare_cdc.py` | valid |
| `data\processed\cdc_kappa10_ready.csv` | `prepare_cdc.py` | **corrupted by conflict markers; rerun `prepare_cdc.py` to fix** |
| `data\processed\cdc_kappa10_meta.json` | `prepare_cdc.py` | valid |
| `data\results_v2\e1_summary.csv` | `run_baseline.py` | valid (from previous run); script currently broken |
| `data\results_v2\e1_per_site.csv` | `run_baseline.py` | valid (from previous run); script currently broken |
| `data\results\dp_pilot_summary.csv` | `dp_pilot.py` | valid (from previous run) |
| `data\results\dp_pilot_per_site.csv` | `dp_pilot.py` | valid (from previous run) |

Other files you may see:

- `data\results\e1_summary.csv` and `data\results\e1_per_site.csv`: older E1 results (previous version of `run_baseline.py`), not overwritten by the current script (which targets `results_v2`).
- `data\processed\cdc_alpha0p3_ready.csv` and `data\processed\cdc_alpha1p0_ready.csv`: older files; no current script in this repo creates them.
- `__pycache__` folders: Python bytecode caches, ignore.

---

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| A CSV starts with `<<<<<<< HEAD` | Unresolved merge conflict. For `cdc_kappa*_ready.csv`, run `prepare_cdc.py` (section 1) to overwrite them cleanly. For `run_baseline.py`, apply the fix in section 3.5. |
| `NameError: name 'm' is not defined` in `prepare_heart.py` | Merge-damaged script. Apply fix in section 3.4, or just use the existing valid `heart_ready.csv` / `scaler_stats.json`. |
| `SyntaxError: invalid decimal literal` at `run_baseline.py` line 30 | Conflict markers in the file. Apply fix in section 3.5. |
| `ModuleNotFoundError: No module named 'opacus'` | `dp_pilot.py` only. Run `.\.venv\Scripts\python.exe -m pip install opacus`. |
| `ModuleNotFoundError: No module named 'ucimlrepo'` | Only `uci_diabetes.py` needs it. Install with `.\.venv\Scripts\python.exe -m pip install ucimlrepo`, or skip that script (raw data already present). |
| `ModuleNotFoundError: No module named 'baselines'` | Run `run_baseline.py` / `dp_pilot.py` from the project root with `.\.venv\Scripts\python.exe -m baselines.run_baseline` or `-m baselines.dp_pilot`. |
| `ModuleNotFoundError: No module named 'numpy'` (or `pandas`, `sklearn`, `torch`) | You are using system Python instead of `.venv`. Run with `.\.venv\Scripts\python.exe` or activate `.venv` first. |
| `ImportError: DLL load failed ... Application Control policy` | Python 3.14 issue on this PC. Recreate `.venv` with the Python 3.10.22 path in section 2.4. |
| `FileNotFoundError ... heart_manifest.csv` | Run `make_split.py` first (section 3.2). |
| `FileNotFoundError ... heart_ready.csv` | The valid file should already be in `data\processed`. If missing, fix `prepare_heart.py` (section 3.4) and run it. |
| `python` points to the wrong Python / missing packages | Use the full `.\.venv\Scripts\python.exe` path. In a fresh shell `python` may resolve to system Python 3.14. |
| `torch` install is very large | Install CPU-only: `.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu`. |
| `pip install -r requirements.txt` cannot find `torch==2.14.1+cpu` | Add `--extra-index-url https://download.pytorch.org/whl/cpu`, or install packages manually as in section 2.2. |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | You do not need activation. Use `.\.venv\Scripts\python.exe` directly, or run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`. |
| Not sure which folder you are in | Run `Get-Location` (or `pwd`). |
| Path with spaces gives an error | Always put the full path in double quotes: `cd "D:\Assets\final year\Project code\Research-Project-Final-Year-"`. |

> Do **not** create `raw` / `processed` folder links (junctions) inside `data\data_preparation` or `data\data_collection`. The scripts now resolve the real `data\raw` and `data\processed` folders automatically. That old workaround from the previous version of this guide is no longer needed.

---

## 7. Useful navigation commands

```powershell
Get-Location                 # show current folder
Get-ChildItem                # list files in current folder
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-"   # go to project root
cd ..                        # go up one folder
cd data                      # go into "data" folder
```

Quick folder map (current repo):

```text
Research-Project-Final-Year-\
|-- HOW_TO_RUN.md                  <- this guide
|-- README.md
|-- requirements.txt               (pinned core packages; no opacus/ucimlrepo)
|-- baselines\
|   |-- dp_pilot.py                (DP pilot T11/T12 - needs opacus)
|   |-- fl_common.py               (helper - do not run directly)
|   `-- run_baseline.py            (E1 baselines - BROKEN: conflict markers, see 3.5)
|-- data\
|   |-- data_collection\
|   |   |-- check_data.py          (works)
|   |   |-- check_features.py      (works, optional diagnostic)
|   |   |-- make_split.py          (works)
|   |   |-- uci_diabetes.py        (optional re-download, needs ucimlrepo)
|   |   `-- uci_heart.py           (optional re-download)
|   |-- data_preparation\
|   |   |-- prepare_cdc.py         (works - run it to fix corrupted CDC CSVs)
|   |   `-- prepare_heart.py       (BROKEN: NameError, see 3.4)
|   |-- processed\                 (ready CSV files, manifest, scaler stats, metadata JSONs)
|   |-- raw\                       (original CSV / data files)
|   |-- results\                   (dp_pilot outputs + older e1 outputs)
|   `-- results_v2\                (current e1 outputs)
|-- docs\
|   |-- cdc_diabetes_dataset_splits.md
|   |-- data_collection_notes.md
|   |-- e1_baseline_update_report.md
|   |-- experiment_overview_e1_results.md
|   `-- heart_disease_raw_data_audit.md
`-- project idea\
```
