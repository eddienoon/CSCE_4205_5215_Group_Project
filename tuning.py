import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from data import get_subjects, get_train_data, get_train_data_tensor
from knn import predict_for_many_k
from rbf import rbf_kernel
from training import predict_logistic, predict_svm, train_logistic, train_rbf_svm

N_SPLITS = 5
WD_GRID = [1e-3, 1e-2, 1e-1]  # logistic regression weight_decay
C_GRID = [1, 10, 100]  # RBF SVM C (larger = weaker regularization)
K_GRID = [1, 3, 5, 7, 9, 11, 15, 21, 31]  # knn k (euclidean, brute force)

X_np, y_np = get_train_data()
X_t, y_t = get_train_data_tensor()
s_train, _ = get_subjects()
gamma = 1.0 / X_np.shape[1]

folds = list(GroupKFold(n_splits=N_SPLITS).split(X_np, y_np, groups=s_train))
for tr, va in folds:
    assert set(s_train[tr]).isdisjoint(set(s_train[va])), "participant in both folds!"

rows = []


def cv_score(name, param, scores):
    rows.append(
        {
            "model": name,
            "param": param,
            "cv_macro_f1": np.mean(scores),
            "cv_std": np.std(scores),
        }
    )
    print(
        f"{name:9s} {param:<8} macro-F1 {np.mean(scores):.4f} (+/- {np.std(scores):.4f})",
        flush=True,
    )


for wd in WD_GRID:
    scores = []
    for tr, va in folds:
        m = train_logistic(X_t[tr], y_t[tr], weight_decay=wd)
        scores.append(f1_score(y_np[va], predict_logistic(m, X_t[va]), average="macro"))
    cv_score("logistic", wd, scores)

# knn: one neighbor search per fold with the largest k, then slice for each k
knn_scores = {k: [] for k in K_GRID}
for tr, va in folds:
    preds = predict_for_many_k(X_np[va], X_np[tr], y_np[tr], K_GRID)
    for k in K_GRID:
        knn_scores[k].append(f1_score(y_np[va], preds[k], average="macro"))
for k in K_GRID:
    cv_score("knn", k, knn_scores[k])

K_full = rbf_kernel(X_np, X_np, gamma).astype(np.float32)
for C in C_GRID:
    scores = []
    for tr, va in folds:
        K_tr = torch.from_numpy(K_full[np.ix_(tr, tr)])
        K_va = torch.from_numpy(K_full[np.ix_(va, tr)])  # val rows vs train cols
        m = train_rbf_svm(K_tr, y_t[tr], C)
        scores.append(f1_score(y_np[va], predict_svm(m, K_va), average="macro"))
    cv_score("rbf_svm", C, scores)

df = pd.DataFrame(rows)
df.to_csv("tuning_results.csv", index=False)

best_lr = df[df.model == "logistic"].loc[lambda d: d.cv_macro_f1.idxmax()]
best_svm = df[df.model == "rbf_svm"].loc[lambda d: d.cv_macro_f1.idxmax()]
best_knn = df[df.model == "knn"].loc[lambda d: d.cv_macro_f1.idxmax()]
best = {
    "knn": {"k": int(best_knn.param), "metric": "euclidean"},
    "logistic": {"weight_decay": float(best_lr.param)},
    "rbf_svm": {"C": float(best_svm.param), "gamma": gamma},
}
print("\nselected:", best)
with open("best_params.json", "w") as f:
    json.dump(best, f, indent=2)