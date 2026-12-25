# compute_accuracy_from_saved.py
# PURPOSE: The report says accuracy and balanced accuracy are "unavailable".
#   They are NOT lost: the saved per-site result files already contain, for every
#   site and seed, the number of test patients (n_test), the number of negatives
#   (n_neg), the recall (sensitivity) and the accuracy (acc).
#   From those four numbers we can rebuild accuracy, balanced accuracy and the
#   "always predict positive" F1 baseline without re-training anything.
# Run from FINAL YEAR (works wherever you saved this file inside the project):
#   python compute_accuracy_from_saved.py        (if the file is in FINAL YEAR)
#   python baselines\compute_accuracy_from_saved.py   (if the file is in baselines)
# Note: run it as a normal script. Do NOT use "python -m" with the .py ending.
# Reads : data\results\e1_per_site.csv   and   data\results\dp_pilot_per_site.csv
# Writes: data\results\accuracy_summary.csv   and   data\results\accuracy_per_site.csv

from pathlib import Path
import numpy as np
import pandas as pd

def find_results_folder():
    """Walk up from this file until we find data\\results, so the script works from any folder."""
    here = Path(__file__).resolve().parent
    for folder in [here, *here.parents]:
        if (folder / "data" / "results").exists():
            return folder / "data" / "results"
    raise SystemExit("Could not find data\\results above " + str(here) + ". Move this file inside FINAL YEAR.")


RESULTS = find_results_folder()
print("Reading results from:", RESULTS)


def add_counts(df):
    """Step 1: rebuild confusion-matrix counts for every site and seed."""
    df = df.copy()
    df["n_pos"] = df["n_test"] - df["n_neg"]          # positive (sick) patients in the test set
    df["correct"] = df["acc"] * df["n_test"]          # number of correct predictions
    df["tp"] = df["recall"] * df["n_pos"]             # sick patients correctly found
    df["tn"] = df["correct"] - df["tp"]               # healthy patients correctly found
    df["always_pos_f1"] = 2 * df["n_pos"] / (df["n_test"] + df["n_pos"])  # F1 of "everyone is sick"
    return df


def pooled(df, group_col):
    """Step 2: pool the four sites for each (method, seed), then average over seeds."""
    rows = []
    for (method, seed), g in df.groupby([group_col, "seed"]):
        sens = g["tp"].sum() / g["n_pos"].sum()        # sensitivity over all test patients
        spec = g["tn"].sum() / g["n_neg"].sum()        # specificity over all test patients
        rows.append({"method": method, "seed": seed,
                     "accuracy": g["correct"].sum() / g["n_test"].sum(),
                     "sensitivity": sens, "specificity": spec,
                     "balanced_accuracy": (sens + spec) / 2})
    out = pd.DataFrame(rows)
    return out.groupby("method")[["accuracy", "sensitivity", "specificity", "balanced_accuracy"]].agg(["mean", "std"])


summary_parts, site_parts = [], []
for fname, label in [("e1_per_site.csv", "E1"), ("dp_pilot_per_site.csv", "DP pilot")]:
    path = RESULTS / fname
    if not path.exists():
        print("skipping (file not found):", path)
        continue
    d = add_counts(pd.read_csv(path))
    print(f"\n=== {label}: pooled over the four test sets (mean and std over seeds) ===")
    s = pooled(d, "method")
    print(s.round(3).to_string())
    s.columns = ["_".join(c) for c in s.columns]
    summary_parts.append(s.reset_index().assign(source=label))

    # Step 3: per-site view, with a balanced accuracy and the trivial F1 baseline next to F1
    d["specificity"] = np.where(d["n_neg"] > 0, d["tn"] / d["n_neg"].replace(0, np.nan), np.nan)
    d["balanced_accuracy"] = (d["recall"] + d["specificity"]) / 2
    per_site = d.groupby(["method", "site"])[["acc", "recall", "specificity", "balanced_accuracy", "f1", "always_pos_f1"]].mean()
    print(f"\n=== {label}: per site (mean over seeds). Compare f1 with always_pos_f1 ===")
    print(per_site.round(3).to_string())
    site_parts.append(per_site.reset_index().assign(source=label))

if summary_parts:
    pd.concat(summary_parts).to_csv(RESULTS / "accuracy_summary.csv", index=False)
    pd.concat(site_parts).to_csv(RESULTS / "accuracy_per_site.csv", index=False)
    print("\nSaved accuracy_summary.csv and accuracy_per_site.csv to", RESULTS)
