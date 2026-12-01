import json
import time

import torch

from data import (
    get_subjects,
    get_test_data,
    get_test_data_tensor,
    get_train_data,
    get_train_data_tensor,
)
from metrics import (
    evaluate,
    hardware_info,
    per_subject_table,
    save_predictions,
    summary_table,
)
from knn import KNN
from rbf import rbf_kernel
from training import predict_logistic, predict_svm, train_logistic, train_rbf_svm

DEVICE = "cpu"

X_train, y_train = get_train_data()
X, y = get_train_data_tensor()
X_test, y_test = get_test_data()
X1, y1 = get_test_data_tensor()
s_train, s_test = get_subjects()

with open("best_params.json") as f:
    best = json.load(f)
print("hardware:", hardware_info(DEVICE))
print("hyperparameters:", best)
results = []

# knn "training" just stores the data, so all the cost is in prediction
k = best["knn"]["k"]
t0 = time.perf_counter()
knn_model = KNN(k=k).fit(X_train, y_train)
t_knn = time.perf_counter() - t0
results.append(
    evaluate("KNN", lambda: knn_model.predict(X_test), y_test, s_test, t_knn)
)

t0 = time.perf_counter()
log_model = train_logistic(X, y, weight_decay=best["logistic"]["weight_decay"])
t_log = time.perf_counter() - t0

results.append(
    evaluate(
        "Logistic regression",
        lambda: predict_logistic(log_model, X1),
        y_test,
        s_test,
        t_log,
    )
)

C, gamma = best["rbf_svm"]["C"], best["rbf_svm"]["gamma"]

t0 = time.perf_counter()
K_train = torch.tensor(rbf_kernel(X_train, X_train, gamma), dtype=torch.float32)
svm_model = train_rbf_svm(K_train, y, C, log_every=50)
t_svm = time.perf_counter() - t0


def predict_rbf():
    K_test = torch.tensor(rbf_kernel(X_test, X_train, gamma), dtype=torch.float32)
    assert K_test.shape == (X_test.shape[0], X_train.shape[0])
    return predict_svm(svm_model, K_test)


results.append(evaluate("RBF SVM", predict_rbf, y_test, s_test, t_svm))

print(
    "\n",
    summary_table(results, path="results_summary.csv").round(4).to_string(index=False),
)
print("\n", per_subject_table(results, path="results_per_subject.csv").round(3))

save_predictions(results, y_test, s_test)  # used by analysis.py