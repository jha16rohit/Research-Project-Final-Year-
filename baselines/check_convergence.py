# check_convergence.py
# PURPOSE: Answer the professor's question "how long did you train, and is it enough?"
#   It does three cheap checks on the heart data. Nothing in your existing results changes.
#   Check 1  Does more training help?   FedAvg with 25, 50, 100, 200 rounds, two learning rates.
#   Check 2  What is the best this model can do?   A standard scikit-learn logistic regression
#            on the pooled training data (the "ceiling" for a 15-input linear model).
#   Check 3  Is the 0.5 cut-off the problem?   Pick the cut-off on the CALIBRATION split
#            (never on test) and report test metrics at that cut-off next to 0.5.
# Run from FINAL YEAR:  python -m baselines.check_convergence
# Output: data\results\convergence_check.csv   (and a printed summary)

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines.fl_common import SITES, load_heart, make_model, fedavg, evaluate

SEEDS = [11, 22, 33]            # three seeds keep this fast; E1 used five
ROUNDS_LIST = [25, 50, 100, 200]
LRS = [0.01, 0.05]              # 0.01 = what we used, 0.05 = best AUC in the learning-rate pilot
EPOCHS, BATCH = 1, 8            # same as the study
OUT = PROJECT_ROOT / "data" / "results"
OUT.mkdir(parents=True, exist_ok=True)

data, feats = load_heart()
d = len(feats)


def probs_and_truth(model, split):
    """Predicted sick-probability and true label for one split, all four sites stacked."""
    p, t = [], []
    for s in SITES:
        X, y = data[s][split]
        with torch.no_grad():
            p.append(torch.sigmoid(model(X).squeeze(1)).numpy())
        t.append(y.numpy().astype(int))
    return np.concatenate(p), np.concatenate(t)


def accuracy_pair(prob, truth, thr):
    """Accuracy and balanced accuracy for one cut-off."""
    pred = (prob >= thr).astype(int)
    sens = (pred[truth == 1] == 1).mean()
    spec = (pred[truth == 0] == 0).mean()
    return float((pred == truth).mean()), float((sens + spec) / 2)


def best_cutoff_on_calibration(model):
    """Check 3: choose the cut-off that maximises balanced accuracy on the calibration split."""
    prob, truth = probs_and_truth(model, "calib")
    grid = np.linspace(0.2, 0.8, 61)
    scores = [accuracy_pair(prob, truth, t)[1] for t in grid]
    return float(grid[int(np.argmax(scores))])


def log_loss_calibration(model):
    """Calibration log-loss: the same quantity used to pick the learning rate."""
    prob, truth = probs_and_truth(model, "calib")
    prob = np.clip(prob, 1e-7, 1 - 1e-7)
    return float(-(truth * np.log(prob) + (1 - truth) * np.log(1 - prob)).mean())


def record(label, lr, rounds, seed, model):
    """Collect every number we want for one trained model."""
    _, summ = evaluate(lambda s: model, data)         # same F1/AUC code as the study
    prob, truth = probs_and_truth(model, "test")
    acc05, bacc05 = accuracy_pair(prob, truth, 0.5)
    thr = best_cutoff_on_calibration(model)
    acc_c, bacc_c = accuracy_pair(prob, truth, thr)
    return {"setting": label, "lr": lr, "rounds": rounds, "seed": seed,
            "worst_site_f1": summ["worst_site_f1"], "pooled_auc": summ["pooled_auc"],
            "accuracy_0.5": acc05, "balanced_acc_0.5": bacc05,
            "calib_cutoff": thr, "accuracy_cut": acc_c, "balanced_acc_cut": bacc_c,
            "calib_logloss": log_loss_calibration(model)}


rows = []
for seed in SEEDS:
    # ---- Check 1: more rounds / other learning rate ----
    for lr in LRS:
        for rounds in ROUNDS_LIST:
            model = fedavg(data, d, rounds, EPOCHS, lr, BATCH, seed)
            rows.append(record("fedavg", lr, rounds, seed, model))
    # ---- Check 2: scikit-learn ceiling on pooled training data ----
    X = torch.cat([data[s]["train"][0] for s in SITES]).numpy()
    y = torch.cat([data[s]["train"][1] for s in SITES]).numpy().astype(int)
    clf = LogisticRegression(max_iter=2000).fit(X, y)
    ceiling = make_model(d, seed)                      # copy sklearn's weights into our torch model
    with torch.no_grad():
        ceiling.weight.copy_(torch.tensor(clf.coef_, dtype=torch.float32))
        ceiling.bias.copy_(torch.tensor(clf.intercept_, dtype=torch.float32))
    rows.append(record("sklearn_ceiling", np.nan, np.nan, seed, ceiling))

res = pd.DataFrame(rows)
res.to_csv(OUT / "convergence_check.csv", index=False)
cols = ["worst_site_f1", "pooled_auc", "accuracy_0.5", "balanced_acc_0.5", "balanced_acc_cut", "calib_logloss"]
print("\nMean over seeds. Look at: do the numbers still rise after 50 rounds? how far is FedAvg from the ceiling?")
print(res.groupby(["setting", "lr", "rounds"], dropna=False)[cols].mean().round(3).to_string())
print("\nSaved to", OUT / "convergence_check.csv")
