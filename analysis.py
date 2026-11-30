import sys

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

PRED_PATH = sys.argv[1] if len(sys.argv) > 1 else "predictions.npz"
CLASS_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]
K = len(CLASS_NAMES)
pd.set_option("display.width", 200)

d = np.load(PRED_PATH)
y, subj = d["y_true"].astype(int), d["subjects"]
models = {k: d[k].astype(int) for k in d.files if k not in ("y_true", "subjects")}

rows = []
for name, p in models.items():
    pr, rc, f1, sup = precision_recall_fscore_support(
        y, p, labels=range(K), zero_division=0
    )
    for k in range(K):
        rows.append(
            {
                "model": name,
                "activity": CLASS_NAMES[k],
                "precision": pr[k],
                "recall": rc[k],
                "f1": f1[k],
                "support": int(sup[k]),
            }
        )
per_class = pd.DataFrame(rows)
per_class.to_csv("per_class_metrics.csv", index=False)
print("=== Per-class F1 ===")
print(
    per_class.pivot(index="activity", columns="model", values="f1")
    .loc[CLASS_NAMES]
    .round(3)
)

rows = []
for name, p in models.items():
    cm = confusion_matrix(y, p, labels=range(K))
    for i in range(K):
        for j in range(K):
            if i != j and cm[i, j] > 0:
                rows.append(
                    {
                        "model": name,
                        "true": CLASS_NAMES[i],
                        "predicted": CLASS_NAMES[j],
                        "count": int(cm[i, j]),
                        "pct_of_true_class": round(100 * cm[i, j] / cm[i].sum(), 1),
                    }
                )
conf = pd.DataFrame(rows).sort_values(["model", "count"], ascending=[True, False])
conf.to_csv("top_confusions.csv", index=False)
print("\n=== Top 3 confusions per model (true -> predicted) ===")
print(conf.groupby("model").head(3).to_string(index=False))

per_subj = pd.DataFrame(
    {
        name: {
            int(s): f1_score(y[subj == s], p[subj == s], average="macro")
            for s in np.unique(subj)
        }
        for name, p in models.items()
    }
)
per_subj.index.name = "subject"
per_subj.to_csv("per_participant_f1.csv")
print("\n=== Per-participant macro-F1 ===")
print(per_subj.round(3))
print("\nrange per model (min - max):")
for name in models:
    print(f"  {name}: {per_subj[name].min():.3f} - {per_subj[name].max():.3f}")

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1, len(models), figsize=(6 * len(models), 5.5), squeeze=False
    )
    for ax, (name, p) in zip(axes[0], models.items()):
        cm = confusion_matrix(y, p, labels=range(K))
        norm = cm / cm.sum(axis=1, keepdims=True)  # row-normalized = per-class recall
        ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
        ax.set_title(name)
        ax.set_xticks(range(K), CLASS_NAMES, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(K), CLASS_NAMES, fontsize=8)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        for i in range(K):
            for j in range(K):
                ax.text(
                    j,
                    i,
                    f"{norm[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if norm[i, j] > 0.5 else "black",
                )
    fig.tight_layout()
    fig.savefig("confusion_matrices.png", dpi=150)
    print("\nsaved confusion_matrices.png")
except ImportError:
    print("\n(matplotlib not installed; skipped confusion_matrices.png)")
