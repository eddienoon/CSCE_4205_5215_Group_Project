# python file for the written k-nearest neighbors
import numpy as np


def sq_euclidean(A, B, B_sq=None):
    A_sq = np.sum(A**2, axis=1).reshape(-1, 1)
    if B_sq is None:
        B_sq = np.sum(B**2, axis=1)
    D = A_sq + B_sq.reshape(1, -1) - 2 * A @ B.T
    return np.maximum(D, 0.0)  # kill tiny negatives from round-off


def nearest_neighbors(X_query, X_train, k, chunk_size=1024):
    X_query = np.asarray(X_query, dtype=np.float64)
    X_train = np.asarray(X_train, dtype=np.float64)
    B_sq = np.sum(X_train**2, axis=1)
    out = np.empty((X_query.shape[0], k), dtype=np.int64)
    # chunks so the full test x train distance matrix isn't in memory at once
    for start in range(0, X_query.shape[0], chunk_size):
        D = sq_euclidean(X_query[start : start + chunk_size], X_train, B_sq)
        idx = np.argpartition(D, k - 1, axis=1)[:, :k]  # k smallest, unsorted
        d_k = np.take_along_axis(D, idx, axis=1)
        out[start : start + chunk_size] = np.take_along_axis(
            idx, np.argsort(d_k, axis=1, kind="stable"), axis=1
        )  # closest first
    return out


def vote(neighbor_labels, num_classes):
    counts = np.zeros((neighbor_labels.shape[0], num_classes), dtype=np.int64)
    rows = np.repeat(np.arange(neighbor_labels.shape[0]), neighbor_labels.shape[1])
    np.add.at(counts, (rows, neighbor_labels.ravel()), 1)
    return counts.argmax(axis=1)  # ties go to the lower class, same as sklearn


class KNN:
    def __init__(self, k=5, num_classes=6, chunk_size=1024):
        self.k = k
        self.num_classes = num_classes
        self.chunk_size = chunk_size

    def fit(self, X, y):
        # no training for knn, just store the data
        self.X_train = np.asarray(X, dtype=np.float64)
        self.y_train = np.asarray(y, dtype=np.int64)
        return self

    def predict(self, X):
        nn_idx = nearest_neighbors(X, self.X_train, self.k, self.chunk_size)
        return vote(self.y_train[nn_idx], self.num_classes)


# used in tuning: neighbors for small k are the first k of the largest k,
# so search once and slice instead of searching for every k
def predict_for_many_k(X_query, X_train, y_train, k_values, num_classes=6):
    nn_idx = nearest_neighbors(X_query, X_train, max(k_values))
    nn_labels = np.asarray(y_train)[nn_idx]
    return {k: vote(nn_labels[:, :k], num_classes) for k in k_values}
