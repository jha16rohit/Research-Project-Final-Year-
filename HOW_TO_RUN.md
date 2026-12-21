# How to Run Everything in This Project

This guide only explains how to run the files. No code was changed.

- **Project root:** `D:\Assets\final year\Project code\Research-Project-Final-Year-`
- **Shell used below:** Windows PowerShell. All commands are copy-paste ready.
- If you use **Command Prompt (cmd)**, replace `cd "..."` with `cd /d "..."`.

---

## 1. Quick answer: run `prepare_cdc.py`

`prepare_cdc.py` is in:

```text
D:\Assets\final year\Project code\Research-Project-Final-Year-\data\data_preparation
```

It reads the CDC 10,000-row sample and creates two federated datasets:

- `data\raw\cdc\cdc_diabetes_10k.csv`  -> input
- `data\processed\cdc_kappa100_ready.csv`  -> output (hospitals similar)
- `data\processed\cdc_kappa10_ready.csv`  -> output (hospitals different)

### Important: why running it directly fails

The script uses the folder it lives in as its root:

```python
ROOT = Path(__file__).resolve().parent
```

So as written, it looks for:

```text
data\data_preparation\raw\cdc\cdc_diabetes_10k.csv
```

and writes to:

```text
data\data_preparation\processed\
```

But in this repo the real folders are one level up:

```text
data\raw\cdc\cdc_diabetes_10k.csv
data\processed\
```

So if you run it directly without fixing the paths, you get `FileNotFoundError`.
Since no code should be changed, use the folder links in section 3 below.

### Copy-paste steps for `prepare_cdc.py`

```powershell
# Step 1: go to the project root
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-"

# Step 2: one-time Python setup (skip if .venv already works)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pandas scikit-learn

# Step 3: one-time folder links (no code change)
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-\data\data_preparation"
if (-not (Test-Path "raw")) { New-Item -ItemType Junction -Path "raw" -Target "..\raw" | Out-Null }
if (-not (Test-Path "processed")) { New-Item -ItemType Junction -Path "processed" -Target "..\processed" | Out-Null }

# Step 4: run the script
..\..\.venv\Scripts\python.exe prepare_cdc.py
```

Expected console output starts with:

```text
===== kappa = 100  ->  cdc_kappa100_ready.csv =====
```

and ends with:

```text
Any missing values? False
```

Check that the output files were updated:

```powershell
Get-ChildItem "D:\Assets\final year\Project code\Research-Project-Final-Year-\data\processed\cdc_kappa*.csv"
```

You should see:

```text
cdc_kappa100_ready.csv
cdc_kappa10_ready.csv
```

> If you already ran the script once without links and an empty `data_preparation\processed` folder exists, delete that empty folder first with `Remove-Item ".\processed"`, then create the links again.

### Alternative if you do not want folder links

Copy the script temporarily into the `data` folder, run it there, then delete the copy:

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-\data"
Copy-Item .\data_preparation\prepare_cdc.py .\prepare_cdc.py
..\.venv\Scripts\python.exe .\prepare_cdc.py
Remove-Item .\prepare_cdc.py
```

This works because the copied script sees `data\raw` and `data\processed` directly. No code is changed.

---

## 2. One-time Python setup

### 2.1 Go to the project root

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-"
```

Check Python:

```powershell
python --version
```

### 2.2 Create a virtual environment

```powershell
python -m venv .venv
```

### 2.3 Install the packages

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install numpy pandas scikit-learn
.\.venv\Scripts\python.exe -m pip install torch
.\.venv\Scripts\python.exe -m pip install ucimlrepo
```

What each package is for:

| Package | Needed for |
|---|---|
| `numpy` | `prepare_cdc.py`, `make_split.py`, `run_baseline.py` |
| `pandas` | all data scripts |
| `scikit-learn` | `prepare_cdc.py`, `make_split.py`, `run_baseline.py` |
| `torch` | only `baselines\run_baseline.py` |
| `ucimlrepo` | only `uci_diabetes.py` (download script, already have the data) |

For `prepare_cdc.py` alone, `numpy pandas scikit-learn` are enough.

If `torch` download is too large/slow, the CPU-only version is enough:

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 2.4 Check that the packages work

```powershell
.\.venv\Scripts\python.exe -c "import numpy, pandas, sklearn; print('CDC packages OK')"
.\.venv\Scripts\python.exe -c "import torch; print('torch', torch.__version__)"
```

### 2.5 If setup fails on this PC

Checked on this PC (21 Dec 2026):

- The default `python` is **3.14.7**, and `numpy`, `pandas`, `scikit-learn`, `torch`, `ucimlrepo` were **not installed** in it.
- On Python 3.14, importing `scikit-learn` failed here with:

  ```text
  ImportError: DLL load failed while importing _openmp_helpers: An Application Control policy has blocked this file.
  ```

- A Python **3.10** is already installed on this PC through `uv`, and it worked for `numpy`, `pandas`, `scikit-learn`.

If you get that DLL error, recreate `.venv` using the Python 3.10 on this PC:

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-"
Remove-Item -Recurse -Force .venv
& "C:\Users\ASUS\AppData\Roaming\uv\python\cpython-3.10.22-windows-x86_64-none\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pandas scikit-learn
```

Then add `torch` and `ucimlrepo` only if you need them:

```powershell
.\.venv\Scripts\python.exe -m pip install torch ucimlrepo
```

### 2.6 Activating the environment (optional)

You do **not** need to activate `.venv` if you call `.venv\Scripts\python.exe` directly as shown above. If you prefer activation:

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-"
.\.venv\Scripts\Activate.ps1
cd .\data\data_preparation
python prepare_cdc.py
```

If PowerShell blocks activation, run this once in the same window:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

---

## 3. Folder links (needed by the data scripts)

The data scripts in `data_collection` and `data_preparation` expect `raw` and `processed` inside their own folder. The real folders are at `data\raw` and `data\processed`.

Create links once in **both** script folders:

### 3.1 Links for `data_preparation`

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-\data\data_preparation"
if (-not (Test-Path "raw")) { New-Item -ItemType Junction -Path "raw" -Target "..\raw" | Out-Null }
if (-not (Test-Path "processed")) { New-Item -ItemType Junction -Path "processed" -Target "..\processed" | Out-Null }
```

### 3.2 Links for `data_collection`

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-\data\data_collection"
if (-not (Test-Path "raw")) { New-Item -ItemType Junction -Path "raw" -Target "..\raw" | Out-Null }
if (-not (Test-Path "processed")) { New-Item -ItemType Junction -Path "processed" -Target "..\processed" | Out-Null }
```

### 3.3 Check the links

```powershell
Get-ChildItem "D:\Assets\final year\Project code\Research-Project-Final-Year-\data\data_preparation" | Select-Object Name, LinkType, Target
Get-ChildItem "D:\Assets\final year\Project code\Research-Project-Final-Year-\data\data_collection" | Select-Object Name, LinkType, Target
```

`raw` and `processed` should show `LinkType` as `Junction`.

If PowerShell says `New-Item : ... already exists`, the link/folder is already there. If `processed` exists as a normal empty folder, remove it and create the link again:

```powershell
Remove-Item ".\processed"
New-Item -ItemType Junction -Path "processed" -Target "..\processed"
```

If `New-Item -ItemType Junction` is not allowed for any reason, use `cmd`:

```powershell
cmd /c mklink /J raw ..\raw
cmd /c mklink /J processed ..\processed
```

---

## 4. How to run every file

All commands below use the `.venv` Python directly, so activation is not required.

### 4.1 `data\data_preparation\prepare_cdc.py`

- **What it does:** builds the CDC federated datasets (10 hospitals x 1,000 patients) for `kappa = 100` and `kappa = 10`.
- **Needs:** `raw` and `processed` links in `data_preparation`; `numpy`, `pandas`, `scikit-learn`.
- **Reads:** `data\raw\cdc\cdc_diabetes_10k.csv`
- **Writes:** `data\processed\cdc_kappa100_ready.csv`, `data\processed\cdc_kappa10_ready.csv`

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-\data\data_preparation"
..\..\.venv\Scripts\python.exe prepare_cdc.py
```

---

### 4.2 `data\data_preparation\prepare_heart.py`

- **What it does:** scales numeric heart features and turns categories into 0/1 columns.
- **Needs:** `processed` link in `data_preparation`; `pandas`.
- **Reads:** `data\processed\heart_manifest.csv`
- **Writes:** `data\processed\heart_ready.csv`, `data\processed\scaler_stats.json`, `data\processed\data_dictionary.csv`
- **Note:** if `heart_manifest.csv` is missing, run `make_split.py` first.

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-\data\data_preparation"
..\..\.venv\Scripts\python.exe prepare_heart.py
```

---

### 4.3 `data\data_collection\check_data.py`

- **What it does:** checks the raw heart and CDC files and prints `PASS` / `FAIL`.
- **Needs:** `raw` link in `data_collection`; `pandas`.
- **Reads:** raw files only (does not write anything).
- **Expected last line:** `All checks passed.`

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-\data\data_collection"
..\..\.venv\Scripts\python.exe check_data.py
```

---

### 4.4 `data\data_collection\make_split.py`

- **What it does:** creates the heart patient roles (protected / reference / calibration / test) and the three reference sets.
- **Needs:** `raw` and `processed` links in `data_collection`; `numpy`, `pandas`, `scikit-learn`.
- **Reads:** `data\raw\heart\processed.cleveland.data`, `processed.hungarian.data`, `processed.switzerland.data`, `processed.va.data`
- **Writes:** `data\processed\heart_manifest.csv`
- **Note:** existing `heart_manifest.csv` is overwritten. The split is deterministic (`SEED = 2026`), so the result is the same.

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-\data\data_collection"
..\..\.venv\Scripts\python.exe make_split.py
```

Expected last line:

```text
All checks passed. Saved: ...\heart_manifest.csv
```

---

### 4.5 `baselines\run_baseline.py`

- **What it does:** runs experiment E1 (centralized, local_only, fedavg for 5 seeds).
- **Needs:** `torch`, `numpy`, `pandas`, `scikit-learn`; `heart_ready.csv` and `scaler_stats.json` in `data\processed`.
- **Reads:** `data\processed\heart_ready.csv`, `data\processed\scaler_stats.json`
- **Writes:** `data\results\e1_summary.csv`, `data\results\e1_per_site.csv`
- **Runtime:** about 1 minute.

Run from the **project root**:

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-"
.\.venv\Scripts\python.exe -m baselines.run_baseline
```

Alternative, from the `baselines` folder:

```powershell
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-\baselines"
..\.venv\Scripts\python.exe run_baseline.py
```

> Use the project root command if you get `ModuleNotFoundError: No module named 'baselines'`.

---

### 4.6 `baselines\fl_common.py`

Do **not** run this directly. It is a helper library imported by `run_baseline.py`. Running it does nothing useful.

---

### 4.7 Scripts that should not be run as-is

These scripts contain old hard-coded paths from another machine/folder. The data is already present in `data\raw`, so they are not needed for the normal pipeline.

| File | Old hard-coded path | Status |
|---|---|---|
| `data\data_collection\check_features.py` | `C:\Users\LENOVO\Desktop\FINAL YEAR\raw\heart` | Fails on this PC; old comparison script |
| `data\data_collection\uci_diabetes.py` | `C:\Users\LENOVO\Desktop\FINAL YEAR\raw\cdc` | Not needed; would write to old `C:\Users\LENOVO\...` path |
| `data\data_collection\uci_heart.py` | `D:\Assets\final year\dataset\data\heart_disease` | Not needed; downloads to a different folder |

---

## 5. Full pipeline order (copy-paste)

```powershell
# 0) One-time setup
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pandas scikit-learn torch ucimlrepo

cd "D:\Assets\final year\Project code\Research-Project-Final-Year-\data\data_preparation"
if (-not (Test-Path "raw")) { New-Item -ItemType Junction -Path "raw" -Target "..\raw" | Out-Null }
if (-not (Test-Path "processed")) { New-Item -ItemType Junction -Path "processed" -Target "..\processed" | Out-Null }

cd "D:\Assets\final year\Project code\Research-Project-Final-Year-\data\data_collection"
if (-not (Test-Path "raw")) { New-Item -ItemType Junction -Path "raw" -Target "..\raw" | Out-Null }
if (-not (Test-Path "processed")) { New-Item -ItemType Junction -Path "processed" -Target "..\processed" | Out-Null }

# 1) Optional raw data check
..\..\.venv\Scripts\python.exe check_data.py

# 2) Heart split manifest
..\..\.venv\Scripts\python.exe make_split.py

# 3) Heart ready data
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-\data\data_preparation"
..\..\.venv\Scripts\python.exe prepare_heart.py

# 4) CDC ready data
..\..\.venv\Scripts\python.exe prepare_cdc.py

# 5) E1 baselines
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-"
.\.venv\Scripts\python.exe -m baselines.run_baseline
```

---

## 6. Output files and which script creates them

| Output file | Created by |
|---|---|
| `data\processed\heart_manifest.csv` | `make_split.py` |
| `data\processed\heart_ready.csv` | `prepare_heart.py` |
| `data\processed\scaler_stats.json` | `prepare_heart.py` |
| `data\processed\data_dictionary.csv` | `prepare_heart.py` |
| `data\processed\cdc_kappa100_ready.csv` | `prepare_cdc.py` |
| `data\processed\cdc_kappa10_ready.csv` | `prepare_cdc.py` |
| `data\results\e1_summary.csv` | `run_baseline.py` |
| `data\results\e1_per_site.csv` | `run_baseline.py` |

Note: `cdc_alpha0p3_ready.csv` and `cdc_alpha1p0_ready.csv` also exist in `data\processed`, but no current script in this repo creates them (they are older files).

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `python` is not recognized | Install Python or use the full path to `python.exe`; `py --version` may also work |
| `ModuleNotFoundError: No module named 'numpy'` (or `pandas`, `sklearn`) | You are using system Python instead of `.venv`. Run with `.\.venv\Scripts\python.exe` or activate `.venv` first |
| `ImportError: DLL load failed ... Application Control policy` | Python 3.14 issue on this PC. Recreate `.venv` with the Python 3.10 path in section 2.5 |
| `FileNotFoundError ... raw\cdc\cdc_diabetes_10k.csv` | The `raw` link is missing in `data_preparation`. Run section 3.1 |
| `FileNotFoundError ... heart_manifest.csv` | Run `make_split.py` first (section 4.4) |
| `FileNotFoundError ... heart_ready.csv` | Run `prepare_heart.py` first (section 4.2) |
| `ModuleNotFoundError: No module named 'baselines'` | Run `run_baseline.py` from the project root with `python -m baselines.run_baseline` |
| `New-Item ... already exists` | The link/folder already exists. Check with `Get-ChildItem`; if it is an empty normal `processed` folder, remove it and create the link |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | You do not need activation. Use `.\.venv\Scripts\python.exe` directly, or run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |
| Output files went to the wrong `processed` folder | You ran a data script without the `raw` / `processed` links. Check section 3 and remove the accidental `processed` folder inside the script folder |
| `torch` install is very large | Install CPU-only: `.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu` |
| Not sure which folder you are in | Run `Get-Location` (or `pwd`) |
| Path with spaces gives an error | Always put the full path in double quotes: `cd "D:\Assets\final year\Project code\Research-Project-Final-Year-"` |

---

## 8. Useful navigation commands

```powershell
Get-Location                 # show current folder
Get-ChildItem                # list files in current folder
cd "D:\Assets\final year\Project code\Research-Project-Final-Year-"   # go to project root
cd ..                        # go up one folder
cd data                      # go into "data" folder
```

Quick folder map:

```text
Research-Project-Final-Year-\
|-- HOW_TO_RUN.md                  <- this guide
|-- README.md
|-- baselines\
|   |-- fl_common.py               (helper - do not run directly)
|   `-- run_baseline.py            (E1 baselines)
|-- data\
|   |-- data_collection\
|   |   |-- check_data.py
|   |   |-- check_features.py      (old path - skip)
|   |   |-- make_split.py
|   |   |-- uci_diabetes.py        (old path - skip)
|   |   `-- uci_heart.py           (old path - skip)
|   |-- data_preparation\
|   |   |-- prepare_cdc.py         (main CDC script)
|   |   `-- prepare_heart.py
|   |-- processed\                 (ready CSV files)
|   |-- raw\                       (original CSV / data files)
|   `-- results\                   (E1 result CSV files)
|-- docs\
`-- project idea\
```
