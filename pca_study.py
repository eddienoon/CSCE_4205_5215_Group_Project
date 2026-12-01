"""Leakage-safe grouped CV and held-out test study of PCA + the repository KNN."""

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from data import get_subjects, get_test_data, get_train_data
from knn import KNN, predict_for_many_k
from metrics import evaluate as shared_evaluate, per_subject_table
from pca import PCA

COMPONENTS = (2, 5, 10, 20, 50, 100, 200, 561)
N_SPLITS = 5
K_GRID = (1, 3, 5, 7, 9, 11, 15, 21, 31)  # same search space as tuning.py
OUTPUT_DIR = Path("pca_study_results")
CLASS_NAMES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
               "SITTING", "STANDING", "LAYING"]


def load_raw_train():
    """Load raw training features so CV can fit all preprocessing inside folds."""
    base = Path("UCI HAR Dataset")
    names = pd.read_csv(base / "features.txt", sep=r"\s+", header=None)[1]
    names = [f"{name}_{i}" for i, name in enumerate(names)]
    X = pd.read_csv(base / "train/X_train.txt", sep=r"\s+", names=names).to_numpy()
    y = pd.read_csv(base / "train/y_train.txt", sep=r"\s+", header=None).squeeze().to_numpy()
    subjects = pd.read_csv(base / "train/subject_train.txt", header=None).squeeze().to_numpy()
    # Match data.py's label encoding (activity IDs are already ordered 1..6).
    return X, y.astype(int) - 1, subjects


def grouped_cv(X, y, subjects):
    """Nested grouped CV; both K selection and PCA are fit within outer folds."""
    scores = {"KNN baseline": []}
    scores.update({f"PCA-{n}": [] for n in COMPONENTS})
    outer_selected_k = []
    folds = GroupKFold(n_splits=N_SPLITS)
    for fold_no, (tr, va) in enumerate(folds.split(X, y, groups=subjects), 1):
        train_subjects, valid_subjects = set(subjects[tr]), set(subjects[va])
        if not train_subjects.isdisjoint(valid_subjects):
            raise AssertionError("participant leakage between CV folds")
        # Inner participant-grouped CV selects k without using outer validation
        # participants. Every inner scaler is also fit on its training rows only.
        inner_scores = {candidate: [] for candidate in K_GRID}
        inner = GroupKFold(n_splits=N_SPLITS)
        for itr, iva in inner.split(X[tr], y[tr], groups=subjects[tr]):
            inner_scaler = StandardScaler().fit(X[tr][itr])
            ix_tr = inner_scaler.transform(X[tr][itr])
            ix_va = inner_scaler.transform(X[tr][iva])
            preds = predict_for_many_k(ix_va, ix_tr, y[tr][itr], K_GRID)
            for candidate in K_GRID:
                inner_scores[candidate].append(
                    f1_score(y[tr][iva], preds[candidate], average="macro")
                )
        selected_k = max(K_GRID, key=lambda candidate: np.mean(inner_scores[candidate]))
        outer_selected_k.append(selected_k)

        scaler = StandardScaler().fit(X[tr])
        x_tr, x_va = scaler.transform(X[tr]), scaler.transform(X[va])
        baseline = KNN(k=selected_k).fit(x_tr, y[tr]).predict(x_va)
        scores["KNN baseline"].append(f1_score(y[va], baseline, average="macro"))
        for n in COMPONENTS:
            reducer = PCA(n).fit(x_tr)
            model = KNN(k=selected_k).fit(reducer.transform(x_tr), y[tr])
            pred = model.predict(reducer.transform(x_va))
            scores[f"PCA-{n}"].append(f1_score(y[va], pred, average="macro"))
        print(f"completed nested grouped CV fold {fold_no}/{N_SPLITS} "
              f"(inner-selected k={selected_k})", flush=True)
    return pd.DataFrame([
        {"model": name, "cv_macro_f1_mean": float(np.mean(values)),
         "cv_macro_f1_std": float(np.std(values)), "fold_scores": json.dumps(values),
         "outer_selected_k": json.dumps(outer_selected_k)}
        for name, values in scores.items()
    ])


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    with open("best_params.json", encoding="utf-8") as f:
        selected = json.load(f)
    k = int(selected["knn"]["k"])
    # Use the canonical loader for the final, held-out evaluation. It fits
    # StandardScaler on the complete train split only, as data.py specifies.
    X_train, y_train = get_train_data()
    X_test, y_test = get_test_data()
    s_train, s_test = get_subjects()
    if not set(s_train).isdisjoint(set(s_test)):
        raise AssertionError("participant leakage between train/test")

    X_raw, y_raw, subject_raw = load_raw_train()
    cv = grouped_cv(X_raw, y_raw, subject_raw)
    cv.to_csv(OUTPUT_DIR / "pca_cv_results.csv", index=False)

    results = []
    start = time.perf_counter()
    baseline = KNN(k=k).fit(X_train, y_train)
    fit_time = time.perf_counter() - start
    results.append(evaluate("KNN baseline", lambda: baseline.predict(X_test),
                            y_test, s_test, fit_time))

    pca_models = {}
    for n in COMPONENTS:
        start = time.perf_counter()
        reducer = PCA(n).fit(X_train)
        train_low = reducer.transform(X_train)
        model = KNN(k=k).fit(train_low, y_train)
        fit_time = time.perf_counter() - start
        pca_models[n] = (reducer, model)
        # Include PCA projection in every timed prediction call.
        results.append(evaluate(
            f"PCA-{n}",
            lambda reducer=reducer, model=model: model.predict(reducer.transform(X_test)),
            y_test, s_test, fit_time,
        ))

    summary_rows = []
    for result in results:
        summary_rows.append({k: v for k, v in result.items()
                             if k not in {"preds", "confusion", "per_subject_f1"}})
    pd.DataFrame(summary_rows).to_csv(OUTPUT_DIR / "pca_test_summary.csv", index=False)
    per_subject_table(results, path=OUTPUT_DIR / "pca_participant_metrics.csv")

    cm_rows = []
    for result in results:
        cm = result["confusion"]
        for i, true_name in enumerate(CLASS_NAMES):
            for j, pred_name in enumerate(CLASS_NAMES):
                cm_rows.append({"model": result["name"], "true": true_name,
                                "predicted": pred_name, "count": int(cm[i, j])})
    pd.DataFrame(cm_rows).to_csv(OUTPUT_DIR / "pca_confusion_matrices.csv", index=False)
    np.savez_compressed(
        OUTPUT_DIR / "pca_predictions.npz", y_true=y_test, subjects=s_test,
        **{r["name"].replace("-", "_"): r["preds"] for r in results},
    )

    fig, axes = plt.subplots(3, 3, figsize=(16, 14))
    for ax, result in zip(axes.flat, results):
        cm = result["confusion"]
        norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
        ax.set_title(result["name"])
        ax.set_xticks(range(6), CLASS_NAMES, rotation=65, ha="right", fontsize=7)
        ax.set_yticks(range(6), CLASS_NAMES, fontsize=7)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        for i in range(6):
            for j in range(6):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=6,
                        color="white" if norm[i, j] > .5 else "black")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "pca_confusion_matrices.png", dpi=160)
    plt.close(fig)

    pca_results = results[1:]
    x_values = np.array(COMPONENTS)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(x_values, [r["macro_f1"] for r in pca_results], marker="o", label="held-out test")
    cv_by_name = cv.set_index("model")
    axes[0].plot(x_values, [cv_by_name.loc[f"PCA-{n}", "cv_macro_f1_mean"] for n in COMPONENTS],
                 marker="s", label="grouped CV")
    axes[0].axhline(results[0]["macro_f1"], linestyle="--", color="gray", label="baseline test")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(x_values, [str(n) for n in COMPONENTS])
    axes[0].set_xlabel("PCA components")
    axes[0].set_ylabel("macro-F1")
    axes[0].legend()
    axes[1].plot(x_values, [r["predict_time_s"] for r in pca_results], marker="o")
    axes[1].axhline(results[0]["predict_time_s"], linestyle="--", color="gray",
                    label="KNN baseline")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(x_values, [str(n) for n in COMPONENTS])
    axes[1].set_xlabel("PCA components")
    axes[1].set_ylabel("median prediction time (s; includes projection)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "pca_performance.png", dpi=180)
    plt.close(fig)

    print("\nPCA study outputs:", OUTPUT_DIR.resolve())
    print(pd.DataFrame(summary_rows)[["name", "macro_f1", "accuracy",
                                      "subject_f1_mean", "train_time_s",
                                      "predict_time_s"]].to_string(index=False))
    print(f"\nSelected KNN k={k}; source: best_params.json")


def evaluate(name, predict_fn, y_true, subjects, train_time, repeats=10):
    """Delegate to project metrics; ``predict_fn`` includes PCA projection."""
    return shared_evaluate(name, predict_fn, y_true, subjects, train_time,
                           n_repeats=repeats, verbose=True)


if __name__ == "__main__":
    main()
