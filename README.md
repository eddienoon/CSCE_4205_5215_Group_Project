# Human Activity Recognition on UCI HAR (CSCE 5215 Group Project)

Team: Mason, Nicholas, Edwin

We compare K-nearest neighbors (KNN), logistic regression, and an RBF-kernel
support vector machine (SVM) on the UCI Human Activity Recognition dataset using
the dataset's participant-separated train/test split. The focused study examines
how the number of PCA components affects KNN macro-F1 and prediction time.

## Repository layout

| File | Purpose |
|---|---|
| `data.py` | Loads the UCI HAR data, checks that train/test participants do not overlap, standardizes (fit on train only), encodes labels |
| `knn.py` | Brute-force KNN written with NumPy matrix operations (Euclidean distance, majority vote) |
| `validate_knn.py` | Checks `knn.py` against scikit-learn's brute-force KNN (expects 100% agreement) |
| `rbf.py` | RBF kernel written with NumPy matrix operations |
| `svm.py` | Linear SVM layer (`nn.Module`) used by the kernel SVM |
| `logistic.py` | Logistic regression layer (`nn.Module`) |
| `training.py` | Training and prediction functions shared by tuning and final runs |
| `tuning.py` | Participant-grouped cross-validation for KNN, logistic regression, and RBF SVM (training set only) |
| `main.py` | Final training with the selected hyperparameters, test evaluation, timing |
| `metrics.py` | Shared evaluation and timing code (macro-F1, accuracy, confusion matrix, per-participant F1, median prediction time, hardware info) |
| `analysis.py` | Error analysis: per-class metrics, common confusions, per-participant results, confusion-matrix figure |
| `TODO` | Organize files to improve readability of the repository |

## Setup

```
python -m venv .venv
.venv\Scripts\activate on Windows
source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
```

## Data

Download the UCI HAR dataset from
https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
and extract it so that the `UCI HAR Dataset/` folder sits next to the scripts.
The scripts read it with relative paths, so run them from the repository root.
The dataset is not included in this repository.

## Reproducing the main results

Run in this order, from the repository root:

```
python tuning.py      # grouped CV on the training set -> best_params.json, tuning_results.csv
python main.py        # final models, test evaluation -> results_summary.csv,
                      #   results_per_subject.csv, predictions.npz
python validate_knn.py  # optional: KNN vs scikit-learn agreement check
python analysis.py    # error analysis -> per_class_metrics.csv, top_confusions.csv,
                      #   per_participant_f1.csv, confusion_matrices.png
```

`main.py` requires `best_params.json`, so `tuning.py` must run first.

## Experimental protocol

- **Split:** the participant-separated train/test split provided with the dataset
  (`train/` and `test/` folders). `data.py` asserts that no participant appears in both.
- **Preprocessing:** `StandardScaler` fit on the training set only, applied to the test set.
- **Hyperparameter selection:** `GroupKFold(n_splits=5)` grouped by participant
  (deterministic, no shuffling) on the training set only, scored by macro-F1.
  KNN: `k` in {1, 3, 5, 7, 9, 11, 15, 21, 31}, Euclidean distance, brute-force search
  (one neighbor search per fold with the largest k, sliced for smaller k).
  Logistic regression: `weight_decay` in {1e-3, 1e-2, 1e-1}. RBF SVM: `C` in
  {1, 10, 100, 1000} with `gamma = 1 / n_features` fixed.
- **Test set:** used only for the final evaluation in `main.py`, never for tuning.
- **Metrics:** macro-F1 (primary), accuracy, confusion matrix, per-participant
  macro-F1, training time, and prediction time (median of 10 runs after one
  warm-up run). For the RBF SVM, training time includes building the training
  kernel matrix and prediction time includes building the test-vs-train kernel matrix.
  KNN training time is only storing the training set; all of its cost is in prediction.
- **Seeds:** the training functions in `training.py` call `torch.manual_seed(42)`.
  Fold splits are deterministic.