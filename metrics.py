import os
import platform
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

CLASS_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]


def hardware_info(device="cpu"):
    info = {
        "processor": platform.processor() or platform.machine(),
        "os": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "device": device,
    }
    if device != "cpu" and torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def evaluate(
    name, predict_fn, y_true, subjects, train_time, n_repeats=10, verbose=True
):
    y_true = np.asarray(y_true)
    subjects = np.asarray(subjects)

    predict_fn()
    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        preds = np.asarray(predict_fn())
        times.append(time.perf_counter() - t0)

    per_subject = {
        int(s): f1_score(y_true[subjects == s], preds[subjects == s], average="macro")
        for s in np.unique(subjects)
    }
    result = {
        "name": name,
        "macro_f1": f1_score(y_true, preds, average="macro"),
        "accuracy": accuracy_score(y_true, preds),
        "subject_f1_mean": float(np.mean(list(per_subject.values()))),
        "subject_f1_min": float(np.min(list(per_subject.values()))),
        "subject_f1_max": float(np.max(list(per_subject.values()))),
        "train_time_s": train_time,
        "predict_time_s": float(np.median(times)),
        "per_subject_f1": per_subject,
        "preds": preds,
        "confusion": confusion_matrix(y_true, preds, labels=range(len(CLASS_NAMES))),
    }

    if verbose:
        print(f"\n=== {name} ===")
        print(f"macro-F1 {result['macro_f1']:.4f} | accuracy {result['accuracy']:.4f}")
        print(
            f"per-participant macro-F1: mean {result['subject_f1_mean']:.4f}, "
            f"min {result['subject_f1_min']:.4f}, max {result['subject_f1_max']:.4f}"
        )
        print(
            f"train {train_time:.2f}s | median predict ({n_repeats} runs) "
            f"{result['predict_time_s']:.4f}s"
        )
        print(pd.DataFrame(result["confusion"], index=CLASS_NAMES, columns=CLASS_NAMES))
    return result


def summary_table(results, path=None):
    cols = [
        "macro_f1",
        "accuracy",
        "subject_f1_mean",
        "subject_f1_min",
        "train_time_s",
        "predict_time_s",
    ]
    df = pd.DataFrame(
        [{"model": r["name"], **{c: r[c] for c in cols}} for r in results]
    )
    if path:
        df.to_csv(path, index=False)
    return df


def per_subject_table(results, path=None):
    df = pd.DataFrame({r["name"]: r["per_subject_f1"] for r in results})
    df.index.name = "subject"
    if path:
        df.to_csv(path)
    return df


def save_predictions(results, y_true, subjects, path="predictions.npz"):
    arrays = {r["name"]: np.asarray(r["preds"]) for r in results}
    np.savez(path, y_true=np.asarray(y_true), subjects=np.asarray(subjects), **arrays)
