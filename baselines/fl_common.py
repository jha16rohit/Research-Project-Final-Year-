# fl_common.py
# PURPOSE: Shared building blocks used by every experiment:
#   - load the heart data (one table per hospital)
#   - a tiny logistic-regression model
#   - local training, FedAvg averaging
#   - the scores we report (F1, recall, accuracy, AUC, worst-site F1)
# You do not run this file directly. run_baselines.py imports it.

import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import f1_score, recall_score, accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent  # C:\Users\LENOVO\Desktop\FINAL YEAR
PROC = ROOT / "data" / "processed"
SITES = ["cleveland", "hungary", "switzerland", "va"]
MIN_PER_CLASS_FOR_AUC = 5     # AUC is only reported if both classes have >= 5 test patients


def load_heart():
    """Return {site: {'train':(X,y), 'ref':(X,y), 'calib':(X,y), 'test':(X,y)}} and the feature names."""
    df = pd.read_csv(PROC / "heart_ready.csv")
    with open(PROC / "scaler_stats.json", "r", encoding="utf-8") as f:
        feats = json.load(f)["features"]
    roles = {"protected": "train", "reference_pool": "ref", "calibration": "calib", "test": "test"}
    data = {}
    for site in SITES:
        data[site] = {}
        for role, key in roles.items():
            part = df[(df.site == site) & (df.split == role)]
            X = torch.tensor(part[feats].values, dtype=torch.float32)   # inputs
            y = torch.tensor(part["y"].values, dtype=torch.float32)     # 0 / 1 labels
            data[site][key] = (X, y)
    return data, feats


def make_model(n_features, seed):
    """Logistic regression = one linear layer. The seed fixes the starting weights."""
    torch.manual_seed(seed)
    return nn.Linear(n_features, 1)


def train_local(model, X, y, epochs, lr, batch_size, seed):
    """Train 'model' on one hospital's data with plain mini-batch SGD."""
    gen = torch.Generator().manual_seed(seed)          # fixes the order of mini-batches
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()                   # standard loss for yes/no labels
    for _ in range(epochs):
        order = torch.randperm(len(X), generator=gen)  # shuffle patients
        for i in range(0, len(X), batch_size):
            idx = order[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(X[idx]).squeeze(1), y[idx])
            loss.backward()
            opt.step()


def fedavg(data, n_features, rounds, epochs, lr, batch_size, seed):
    """Federated Averaging: each round every hospital trains a copy of the global
    model on its own data, then the server averages the copies, weighted by the
    number of training patients. Raw patient data never leaves a hospital."""
    global_model = make_model(n_features, seed)
    for r in range(rounds):
        states, sizes = [], []
        for site in SITES:
            local = copy.deepcopy(global_model)        # start from the current global model
            X, y = data[site]["train"]
            train_local(local, X, y, epochs, lr, batch_size, seed * 1000 + r)
            states.append(local.state_dict())
            sizes.append(len(X))
        w = np.array(sizes) / sum(sizes)               # bigger hospital counts more
        averaged = {k: sum(w[i] * states[i][k] for i in range(len(states))) for k in states[0]}
        global_model.load_state_dict(averaged)
    return global_model


def site_metrics(model, X, y):
    """Scores of one model on one hospital's test patients (threshold 0.5)."""
    with torch.no_grad():
        prob = torch.sigmoid(model(X).squeeze(1)).numpy()     # predicted chance of disease
    truth = y.numpy().astype(int)
    pred = (prob >= 0.5).astype(int)
    pos, neg = int(truth.sum()), int((truth == 0).sum())
    ok_auc = pos >= MIN_PER_CLASS_FOR_AUC and neg >= MIN_PER_CLASS_FOR_AUC
    return {"n_test": len(truth), "n_neg": neg,
            "f1": f1_score(truth, pred, zero_division=0),
            "recall": recall_score(truth, pred, zero_division=0),
            "acc": accuracy_score(truth, pred),
            "auc": roc_auc_score(truth, prob) if ok_auc else np.nan,   # nan = not reliable
            "_prob": prob, "_truth": truth}


def evaluate(model_for_site, data):
    """Score every hospital. 'model_for_site' is a function: site name -> model.
    Returns per-site scores and the summary numbers we report in the paper."""
    per_site, probs, truths = {}, [], []
    for site in SITES:
        X, y = data[site]["test"]
        m = site_metrics(model_for_site(site), X, y)
        probs.append(m.pop("_prob")); truths.append(m.pop("_truth"))
        per_site[site] = m
    f1s = [per_site[s]["f1"] for s in SITES]
    aucs = [per_site[s]["auc"] for s in SITES]
    pooled_auc = roc_auc_score(np.concatenate(truths), np.concatenate(probs))
    summary = {"worst_site_f1": min(f1s), "mean_f1": float(np.mean(f1s)),
               "worst_site_auc": float(np.nanmin(aucs)) if not np.all(np.isnan(aucs)) else np.nan,
               "pooled_auc": pooled_auc}
    return per_site, summary
